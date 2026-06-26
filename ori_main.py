import ast
import glob
import numpy as np
import runpy
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPolygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
import rbf_net
import time
import os

# Base directory for saving results
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Multi-angle case configuration
AIRFOIL_FALLBACK_FILE = os.path.join(BASE_DIR, 'airfoil.txt')
AIRFOIL_SOURCE_DIR = os.path.join(BASE_DIR, '0-10机翼原轮廓')
AIRFOIL_OUTPUT_DIR = os.path.join(BASE_DIR, '0-10机翼变换轮廓_仅代码变换')
NUMERICAL_DATA_DIR = os.path.join(BASE_DIR, '0-10机翼comsol')

TRAIN_ANGLE_DEGS = [0, 2, 4, 8, 10]
EVAL_EXTRA_ANGLE_DEGS = [3, 6]
ALL_EVAL_ANGLE_DEGS = sorted(set(TRAIN_ANGLE_DEGS + EVAL_EXTRA_ANGLE_DEGS))


def build_case(deg):
    deg_str = f"{deg:02d}"
    return {
        'tag': f'pitch{deg_str}deg',
        'aoa_deg': float(deg),
        'airfoil_source': os.path.join(AIRFOIL_SOURCE_DIR, f'n0009sm-{deg_str}.txt'),
        'airfoil_output': os.path.join(AIRFOIL_OUTPUT_DIR, f'pitch{deg_str}deg.txt'),
        'numerical_data': os.path.join(NUMERICAL_DATA_DIR, f'n0009sm-{deg_str}_transformed_code.txt'),
    }


ANGLE_CASES = [build_case(deg) for deg in TRAIN_ANGLE_DEGS]
EVAL_CASES = [build_case(deg) for deg in ALL_EVAL_ANGLE_DEGS]

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device:", device)

# Training control
TRAIN_MODEL = True  # Set to False to load existing model and visualize only
  
# General parameters
weights = 1
iterations = 1000
learning_rate = 1e-3

# Data-driven settings
DATA_PERCENTAGE = 99.0  # 数据点在总训练点中的百分比：data_points / (data_points + collocation_points) * 100
# 推荐值：0%, 5%, 10%, 15%, 20%, 25%等，设置>=99%时使用所有可用数据
data_weight = 6400.0  # 数据loss的权重

# Problem parameters
k0 = 5
wave_len = 2 * np.pi / k0
length_x = 3.0  # X-direction domain: [-1.5, 1.5]
length_y = 1.2  # Y-direction domain: [-0.6, 0.6]
AOA_DEG = 0.0  # Compatibility placeholder (actual training uses ANGLE_CASES)
AOA_SCALE_DEG = 100.0  # Normalize AoA so 10deg->0.1, 20deg->0.2, 1deg->0.01
AOA_NORM = AOA_DEG / AOA_SCALE_DEG
n_wave = 20
h_elem = wave_len / n_wave
nx = int(length_x / h_elem)  # Use length_x for grid calculation
ny = int(length_y / h_elem)  # Grid points in y-direction

# RBF parameters
n_in = 3
n_out = 2  # Only E field (real and imaginary parts)
b = 5
n_neu_x = nx + 6
n_neu_y = ny + 6
n_neu_a = 4
c_x = [-length_x / 2 - length_x / 20, length_x / 2 + length_x / 20]
c_y = [-length_y / 2 - length_y / 20, length_y / 2 + length_y / 20]
_aoa_norm_values = [case['aoa_deg'] / AOA_SCALE_DEG for case in ANGLE_CASES]
c_a = [min(_aoa_norm_values), max(_aoa_norm_values)]


def append_aoa_column(points_xy, aoa_norm):
    """Append normalized AoA column so network input becomes [x, y, a]."""
    aoa_col = np.full((points_xy.shape[0], 1), aoa_norm, dtype=points_xy.dtype)
    return np.hstack([points_xy, aoa_col])


# ==================== Geometry Classes ====================
class RectangleGeometry:
    """Rectangle geometry"""

    def __init__(self, xmin, xmax, ymin, ymax):
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.bbox = np.array([[xmin, ymin], [xmax, ymax]])

    def inside(self, x):
        """Check if points are inside rectangle (including boundary)"""
        return np.logical_and.reduce([
            x[:, 0] >= self.xmin,
            x[:, 0] <= self.xmax,
            x[:, 1] >= self.ymin,
            x[:, 1] <= self.ymax
        ])

    def on_boundary(self, x):
        """Check if points are on rectangle boundary"""
        x_on = np.logical_or(
            np.isclose(x[:, 0], self.xmin),
            np.isclose(x[:, 0], self.xmax)
        )
        y_on = np.logical_or(
            np.isclose(x[:, 1], self.ymin),
            np.isclose(x[:, 1], self.ymax)
        )
        inside_x = np.logical_and(x[:, 0] >= self.xmin, x[:, 0] <= self.xmax)
        inside_y = np.logical_and(x[:, 1] >= self.ymin, x[:, 1] <= self.ymax)

        return np.logical_and(np.logical_or(x_on, y_on),
                              np.logical_and(inside_x, inside_y))

    def boundary_normal(self, x):
        """Compute outward unit normal at boundary points"""
        normals = np.zeros_like(x)

        for i, point in enumerate(x):
            # Determine which edge the point is on
            if np.isclose(point[0], self.xmin):
                normals[i] = [-1, 0]  # Left edge, normal points left
            elif np.isclose(point[0], self.xmax):
                normals[i] = [1, 0]  # Right edge, normal points right
            elif np.isclose(point[1], self.ymin):
                normals[i] = [0, -1]  # Bottom edge, normal points down
            elif np.isclose(point[1], self.ymax):
                normals[i] = [0, 1]  # Top edge, normal points up
            else:
                # Point is not exactly on boundary, use closest boundary
                dist_to_left = abs(point[0] - self.xmin)
                dist_to_right = abs(point[0] - self.xmax)
                dist_to_bottom = abs(point[1] - self.ymin)
                dist_to_top = abs(point[1] - self.ymax)

                min_dist = min(dist_to_left, dist_to_right, dist_to_bottom, dist_to_top)

                if np.isclose(min_dist, dist_to_left):
                    normals[i] = [-1, 0]
                elif np.isclose(min_dist, dist_to_right):
                    normals[i] = [1, 0]
                elif np.isclose(min_dist, dist_to_bottom):
                    normals[i] = [0, -1]
                elif np.isclose(min_dist, dist_to_top):
                    normals[i] = [0, 1]

        return normals

    def random_points(self, n, sampler='Hammersley'):
        """Generate random points inside rectangle"""
        if sampler == 'Hammersley':
            # Use Hammersley sequence
            try:
                import skopt
                sampler_obj = skopt.sampler.Hammersly(min_skip=-1, max_skip=-1)
                space = [(0.0, 1.0), (0.0, 1.0)]
                samples = np.array(sampler_obj.generate(space, n))
            except:
                # Fallback to pseudorandom
                samples = np.random.rand(n, 2)
        else:
            samples = np.random.rand(n, 2)

        # Map from [0,1]^2 to rectangle
        points = np.zeros((n, 2))
        points[:, 0] = self.xmin + samples[:, 0] * (self.xmax - self.xmin)
        points[:, 1] = self.ymin + samples[:, 1] * (self.ymax - self.ymin)
        return points

    def random_boundary_points(self, n):
        """Generate random points on rectangle boundary"""
        # Distribute points on 4 edges proportional to their length
        perimeter = 2 * (self.xmax - self.xmin) + 2 * (self.ymax - self.ymin)
        n_bottom = int(n * (self.xmax - self.xmin) / perimeter)
        n_top = int(n * (self.xmax - self.xmin) / perimeter)
        n_left = int(n * (self.ymax - self.ymin) / perimeter)
        n_right = n - n_bottom - n_top - n_left

        points = []
        # Bottom edge
        t = np.random.rand(n_bottom)
        points.append(np.stack([self.xmin + t * (self.xmax - self.xmin),
                                np.full(n_bottom, self.ymin)], axis=1))
        # Top edge
        t = np.random.rand(n_top)
        points.append(np.stack([self.xmin + t * (self.xmax - self.xmin),
                                np.full(n_top, self.ymax)], axis=1))
        # Left edge
        t = np.random.rand(n_left)
        points.append(np.stack([np.full(n_left, self.xmin),
                                self.ymin + t * (self.ymax - self.ymin)], axis=1))
        # Right edge
        t = np.random.rand(n_right)
        points.append(np.stack([np.full(n_right, self.xmax),
                                self.ymin + t * (self.ymax - self.ymin)], axis=1))

        return np.vstack(points)

class Polygon:
    """Polygon geometry (simple polygon without self-intersection)"""

    def __init__(self, vertices):
        """
        Args:
            vertices: List of [x, y] coordinates of polygon vertices
                     Order can be clockwise or counterclockwise
        """
        self.vertices = np.array(vertices, dtype=np.float64)
        self.nvertices = len(self.vertices)

        # Compute signed area to determine orientation
        self.area = self._polygon_signed_area()

        # Ensure counterclockwise orientation
        if self.area < 0:
            self.area = -self.area
            self.vertices = np.flipud(self.vertices)

        # Compute edge information
        self.segments = np.roll(self.vertices, -1, axis=0) - self.vertices
        self.edge_lengths = np.linalg.norm(self.segments, axis=1)
        self.perimeter = np.sum(self.edge_lengths)

        # Compute outward normals (90 degree clockwise rotation of edges)
        self.normals = np.zeros_like(self.segments)
        self.normals[:, 0] = self.segments[:, 1]
        self.normals[:, 1] = -self.segments[:, 0]
        self.normals = self.normals / self.edge_lengths[:, np.newaxis]

        # Bounding box
        self.bbox = np.array([np.min(self.vertices, axis=0),
                              np.max(self.vertices, axis=0)])

    def _polygon_signed_area(self):
        """Compute signed area using shoelace formula"""
        x = self.vertices[:, 0]
        y = self.vertices[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    def inside(self, x):
        """Check if points are inside polygon using winding number algorithm"""

        def winding_number(point):
            wn = 0
            for i in range(self.nvertices):
                v0 = self.vertices[i]
                v1 = self.vertices[(i + 1) % self.nvertices]

                if v0[1] <= point[1]:
                    if v1[1] > point[1]:  # Upward crossing
                        if self._is_left(v0, v1, point) > 0:
                            wn += 1
                else:
                    if v1[1] <= point[1]:  # Downward crossing
                        if self._is_left(v0, v1, point) < 0:
                            wn -= 1
            return wn != 0

        return np.array([winding_number(point) for point in x])

    def _is_left(self, P0, P1, P2):
        """Test if point P2 is left of line P0->P1"""
        return (P1[0] - P0[0]) * (P2[1] - P0[1]) - (P2[0] - P0[0]) * (P1[1] - P0[1])

    def on_boundary(self, x):
        """Check if points are on polygon boundary"""
        on_bdry = np.zeros(len(x), dtype=bool)

        for i in range(self.nvertices):
            v0 = self.vertices[i]
            v1 = self.vertices[(i + 1) % self.nvertices]

            # Distance from point to edge endpoints
            d0 = np.linalg.norm(x - v0, axis=1)
            d1 = np.linalg.norm(x - v1, axis=1)
            edge_len = self.edge_lengths[i]

            # Point is on edge if d0 + d1 ≈ edge_length
            on_bdry |= np.isclose(d0 + d1, edge_len)

        return on_bdry

    def boundary_normal(self, x):
        """Compute outward unit normal at boundary points"""
        normals = np.zeros_like(x)

        for i, point in enumerate(x):
            # Find which edge the point is on
            for j in range(self.nvertices):
                v0 = self.vertices[j]
                v1 = self.vertices[(j + 1) % self.nvertices]

                d0 = np.linalg.norm(point - v0)
                d1 = np.linalg.norm(point - v1)

                if np.isclose(d0 + d1, self.edge_lengths[j]):
                    normals[i] = self.normals[j]
                    break

        return normals

    def random_points(self, n, sampler='Hammersley'):
        """Generate random points inside polygon using rejection sampling"""
        points = []
        vbbox = self.bbox[1] - self.bbox[0]

        while len(points) < n:
            # Generate candidates in bounding box
            if sampler == 'Hammersley' and len(points) == 0:
                try:
                    import skopt
                    sampler_obj = skopt.sampler.Hammersly(min_skip=-1, max_skip=-1)
                    space = [(0.0, 1.0), (0.0, 1.0)]
                    samples = np.array(sampler_obj.generate(space, n * 2))
                    candidates = samples * vbbox + self.bbox[0]
                except:
                    candidates = np.random.rand(n * 2, 2) * vbbox + self.bbox[0]
            else:
                candidates = np.random.rand(n * 2, 2) * vbbox + self.bbox[0]

            # Filter points inside polygon
            mask = self.inside(candidates)
            points.extend(candidates[mask])

        return np.array(points[:n])

    def random_boundary_points(self, n):
        """Generate random points on polygon boundary"""
        # Distribute points according to edge lengths
        u = np.random.rand(n) * self.perimeter

        points = []
        for i in range(n):
            # Find which edge this point belongs to
            cumulative_length = 0
            for j in range(self.nvertices):
                if u[i] <= cumulative_length + self.edge_lengths[j]:
                    # Interpolate along edge j
                    t = (u[i] - cumulative_length) / self.edge_lengths[j]
                    v0 = self.vertices[j]
                    v1 = self.vertices[(j + 1) % self.nvertices]
                    point = v0 + t * (v1 - v0)
                    points.append(point)
                    break
                cumulative_length += self.edge_lengths[j]

        return np.array(points)

class GeometryDifference:
    """Geometry representing A - B (A minus B)"""

    def __init__(self, geom_a, geom_b):
        self.geom_a = geom_a
        self.geom_b = geom_b

    def inside(self, x):
        """Points inside A but not inside B"""
        return np.logical_and(self.geom_a.inside(x),
                              np.logical_not(self.geom_b.inside(x)))

    def on_boundary(self, x):
        """Points on boundary of A or on boundary of B (if inside A)"""
        on_a_boundary = np.logical_and(self.geom_a.on_boundary(x),
                                       np.logical_not(self.geom_b.inside(x)))
        on_b_boundary = np.logical_and(self.geom_b.on_boundary(x),
                                       self.geom_a.inside(x))
        return np.logical_or(on_a_boundary, on_b_boundary)

    def random_points(self, n, sampler='Hammersley'):
        """Generate random points in A - B"""
        # Generate points in A and filter out those in B
        # Generate extra points to account for filtering
        n_samples = int(n * 1.5)
        points_a = self.geom_a.random_points(n_samples, sampler)
        # Filter out points inside B
        mask = np.logical_not(self.geom_b.inside(points_a))
        points = points_a[mask]
        # If we don't have enough, generate more
        while len(points) < n:
            more_points = self.geom_a.random_points(n_samples, sampler='pseudo')
            mask = np.logical_not(self.geom_b.inside(more_points))
            points = np.vstack([points, more_points[mask]])

        return points

    def random_boundary_points(self, n):
        """Generate random points on boundary of A - B"""
        # Split between outer boundary (A) and inner boundary (B)
        n_outer = n // 2
        n_inner = n - n_outer

        # Outer boundary: points on A that are not in B
        outer_points = self.geom_a.random_boundary_points(n_outer * 2)

        mask = np.logical_not(self.geom_b.inside(outer_points))
        outer_points = outer_points[mask]

        # Inner boundary: points on B
        inner_points = self.geom_b.random_boundary_points(n_inner)

        return np.vstack([outer_points, inner_points])

    def boundary_normal(self, x):
        """Compute boundary normal (outward from domain)"""
        normals = np.zeros_like(x)

        # For points on outer boundary (A), use A's normal
        on_a = self.geom_a.on_boundary(x)

        # Handle different geometry types for outer boundary
        if isinstance(self.geom_a, RectangleGeometry):
            for i, point in enumerate(x):
                if not on_a[i]:
                    continue
                # Determine which edge
                if np.isclose(point[0], self.geom_a.xmin):
                    normals[i] = [-1, 0]
                elif np.isclose(point[0], self.geom_a.xmax):
                    normals[i] = [1, 0]
                elif np.isclose(point[1], self.geom_a.ymin):
                    normals[i] = [0, -1]
                elif np.isclose(point[1], self.geom_a.ymax):
                    normals[i] = [0, 1]
        elif isinstance(self.geom_a, Polygon):
            # These geometries have their own boundary_normal methods
            a_normals = self.geom_a.boundary_normal(x)
            normals[on_a] = a_normals[on_a]

        # For points on inner boundary (B), use negative of B's normal (pointing into domain)
        on_b = self.geom_b.on_boundary(x)

        # Handle different geometry types for inner boundary
        if isinstance(self.geom_b, RectangleGeometry):
            for i, point in enumerate(x):
                if not on_b[i]:
                    continue
                # Determine which edge - 注意方向要取反
                if np.isclose(point[0], self.geom_b.xmin):
                    normals[i] = [1, 0]  # 指向域内
                elif np.isclose(point[0], self.geom_b.xmax):
                    normals[i] = [-1, 0]  # 指向域内
                elif np.isclose(point[1], self.geom_b.ymin):
                    normals[i] = [0, 1]  # 指向域内
                elif np.isclose(point[1], self.geom_b.ymax):
                    normals[i] = [0, -1]
        elif isinstance(self.geom_b, Polygon):
            # These geometries have their own boundary_normal methods
            # Negate the normal to point into the domain
            b_normals = self.geom_b.boundary_normal(x)
            normals[on_b] = -b_normals[on_b]

        return normals

# ==================== Sampling Functions ====================
def hammersley_sample(n, dim):
    """Generate Hammersley sequence samples"""
    try:
        import skopt
        sampler = skopt.sampler.Hammersly(min_skip=-1, max_skip=-1)
        space = [(0.0, 1.0)] * dim
        return np.array(sampler.generate(space, n))
    except:
        # Fallback to pseudorandom
        return np.random.rand(n, dim)

# ==================== Data Loading Functions ====================
def load_numerical_data(filepath, k0):
    """
    读取数值模拟数据文件，并转换为散射场数据
    Args:
        filepath: 数据文件路径
        k0: 波数
    Returns:
        coords: 坐标数组 [N, 2]
        values: 散射场电场值数组 [N, 2] (实部, 虚部)
    """
    data = np.loadtxt(filepath, skiprows=9)
    coords = data[:, :2]  # 前两列是坐标
    values = data[:, 2:4]  # 后两列是总场电场实部和虚部

    # 数值数据是总场，减去入射场得到散射场
    incident_field = np.exp(1j * k0 * coords[:, 0:1])
    incident_real = np.real(incident_field).flatten()
    incident_imag = np.imag(incident_field).flatten()

    values[:, 0] = values[:, 0] - incident_real
    values[:, 1] = values[:, 1] - incident_imag

    return coords, values

# ==================== PDE and Boundary Condition Functions ====================
def pde_residual(x, y, k0):
    y0 = y[:, 0:1]  # real part
    y1 = y[:, 1:2]  # imaginary part

    # 计算梯度
    grad_y0 = torch.autograd.grad(y0.sum(), x, create_graph=True)[0]
    grad_y1 = torch.autograd.grad(y1.sum(), x, create_graph=True)[0]

    # 计算拉普拉斯算子
    laplacian_y0 = 0
    laplacian_y1 = 0
    for i in range(2):
        grad2_y0 = torch.autograd.grad(grad_y0[:, i].sum(), x, create_graph=True)[0][:, i:i + 1]
        grad2_y1 = torch.autograd.grad(grad_y1[:, i].sum(), x, create_graph=True)[0][:, i:i + 1]
        laplacian_y0 += grad2_y0
        laplacian_y1 += grad2_y1

    # Helmholtz方程: Δu + k^2 * u = 0
    residual_0 = laplacian_y0 + k0 ** 2 * y0
    residual_1 = laplacian_y1 + k0 ** 2 * y1

    return [residual_0, residual_1]

def compute_normal_derivative(y, x, normal, component):
    """
    Compute normal derivative: dy/dn = ∇y · n

    Args:
        y: output tensor
        x: input tensor
        normal: normal vectors [batch, 2]
        component: which output component
    """
    grad_outputs = torch.ones_like(y[:, component:component + 1])
    dy_dx = torch.autograd.grad(
        outputs=y[:, component:component + 1],
        inputs=x,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True
    )[0]

    # Dot product with normal
    dy_dn = dy_dx[:, 0:1] * normal[:, 0:1] + dy_dx[:, 1:2] * normal[:, 1:2]
    return dy_dn

# Boundary condition functions for E field only
def func0_outer_robin(y):
    """Real part of Robin BC on outer boundary: dy/dn = -k0 * y_imag"""
    return -k0 * y[:, 1:2]

def func1_outer_robin(y):
    """Imaginary part of Robin BC on outer boundary: dy/dn = k0 * y_real"""
    return k0 * y[:, 0:1]


def sanitize_vertices(vertices, tol=1e-12):
    """Remove duplicate adjacent points to avoid zero-length polygon edges."""
    if len(vertices) == 0:
        return vertices
    cleaned = [vertices[0]]
    for point in vertices[1:]:
        if np.linalg.norm(point - cleaned[-1]) > tol:
            cleaned.append(point)
    cleaned = np.array(cleaned)
    if len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= tol:
        cleaned = cleaned[:-1]
    return cleaned


def load_transform_save_airfoil(case):
    """Load source airfoil, center+scale it, and save transformed coordinates."""
    airfoil_path = case['airfoil_source'] if os.path.exists(case['airfoil_source']) else AIRFOIL_FALLBACK_FILE
    if not os.path.exists(airfoil_path):
        raise FileNotFoundError(f"Airfoil file not found for case {case['tag']}: {airfoil_path}")

    print(f"Loading airfoil geometry ({case['tag']}) from {airfoil_path}...")
    try:
        with open(airfoil_path, 'r', encoding='utf-8-sig') as f:
            airfoil_coords = np.loadtxt(f)
    except UnicodeDecodeError:
        # Fallback for legacy local encodings.
        airfoil_coords = np.loadtxt(airfoil_path)

    x_min, x_max = np.min(airfoil_coords[:, 0]), np.max(airfoil_coords[:, 0])
    y_min, y_max = np.min(airfoil_coords[:, 1]), np.max(airfoil_coords[:, 1])
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    airfoil_coords[:, 0] -= center_x
    airfoil_coords[:, 1] -= center_y

    scale_factor = 2.0
    airfoil_coords *= scale_factor
    airfoil_coords = sanitize_vertices(airfoil_coords)

    print(f"[{case['tag']}] Airfoil centered and scaled by {scale_factor}")
    print(f"[{case['tag']}] New bounds: X[{np.min(airfoil_coords[:, 0]):.3f}, {np.max(airfoil_coords[:, 0]):.3f}], "
          f"Y[{np.min(airfoil_coords[:, 1]):.3f}, {np.max(airfoil_coords[:, 1]):.3f}]")

    os.makedirs(AIRFOIL_OUTPUT_DIR, exist_ok=True)
    np.savetxt(case['airfoil_output'], airfoil_coords, fmt='%.6f',
               header='Transformed airfoil coordinates (centered and scaled)\nX Y',
               comments='# ')
    print(f"[{case['tag']}] Transformed airfoil saved to {case['airfoil_output']}")

    return airfoil_coords

# ==================== Training Loop ====================
def train_model():
    """Main training function: jointly train on multiple AoA cases in ANGLE_CASES."""

    print("Training AoA cases:", [f"{case['tag']}({case['aoa_deg']}deg)" for case in ANGLE_CASES])
    print("Evaluation AoA cases:", [f"{case['tag']}({case['aoa_deg']}deg)" for case in EVAL_CASES])

    outer = RectangleGeometry(-length_x / 2, length_x / 2, -length_y / 2, length_y / 2)
    num_domain = nx ** 2
    num_boundary = 15 * nx
    num_collocation = num_domain + num_boundary
    case_infos = []

    for case in ANGLE_CASES:
        aoa_norm = case['aoa_deg'] / AOA_SCALE_DEG
        vertices = load_transform_save_airfoil(case)
        inner = Polygon(vertices)
        geom = GeometryDifference(outer, inner)

        print(f"[{case['tag']}] Sampling training points...")
        domain_points = geom.random_points(num_domain, sampler='Hammersley')
        boundary_points = geom.random_boundary_points(num_boundary)

        inner_mask = inner.on_boundary(boundary_points)
        outer_mask = outer.on_boundary(boundary_points)
        bc_inner_points = boundary_points[inner_mask]
        bc_outer_points = boundary_points[outer_mask]
        bc_outer_normals = geom.boundary_normal(bc_outer_points)

        domain_points_model = append_aoa_column(domain_points, aoa_norm)
        bc_inner_points_model = append_aoa_column(bc_inner_points, aoa_norm)
        bc_outer_points_model = append_aoa_column(bc_outer_points, aoa_norm)

        domain_points_t = torch.tensor(domain_points_model, dtype=torch.float32, device=device, requires_grad=True)
        bc_inner_points_t = torch.tensor(bc_inner_points_model, dtype=torch.float32, device=device, requires_grad=True)
        bc_outer_points_t = torch.tensor(bc_outer_points_model, dtype=torch.float32, device=device, requires_grad=True)
        bc_outer_normals_t = torch.tensor(bc_outer_normals, dtype=torch.float32, device=device)

        numerical_coords, numerical_values = None, None
        data_points_t = None
        data_values_t = None
        num_data_points = 0
        data_file = case['numerical_data']

        if os.path.exists(data_file):
            print(f"[{case['tag']}] Loading numerical data from {data_file}...")
            numerical_coords, numerical_values = load_numerical_data(data_file, k0)
            valid_mask = np.logical_not(inner.inside(numerical_coords))
            numerical_coords = numerical_coords[valid_mask]
            numerical_values = numerical_values[valid_mask]

            if DATA_PERCENTAGE <= 0.0:
                n_select = 0
            elif DATA_PERCENTAGE >= 99.0:
                n_select = len(numerical_coords)
            else:
                n_select = int(num_collocation * DATA_PERCENTAGE / (100.0 - DATA_PERCENTAGE))

            n_total = len(numerical_coords)
            n_select = min(n_select, n_total)

            if n_select > 0:
                indices = np.random.choice(n_total, n_select, replace=False)
                numerical_coords = numerical_coords[indices]
                numerical_values = numerical_values[indices]
                num_data_points = len(numerical_coords)
                numerical_coords_model = append_aoa_column(numerical_coords, aoa_norm)
                data_points_t = torch.tensor(numerical_coords_model, dtype=torch.float32, device=device, requires_grad=True)
                data_values_t = torch.tensor(numerical_values, dtype=torch.float32, device=device)
        else:
            print(f"[{case['tag']}] Warning: Data file not found: {data_file}")

        print(f"[{case['tag']}] Domain points: {len(domain_points)} | Inner BC: {len(bc_inner_points)} | Outer BC: {len(bc_outer_points)} | Data: {num_data_points}")

        case_infos.append({
            'tag': case['tag'],
            'aoa_deg': case['aoa_deg'],
            'aoa_norm': aoa_norm,
            'geom': geom,
            'bc_inner_points': bc_inner_points,
            'domain_points_t': domain_points_t,
            'bc_inner_points_t': bc_inner_points_t,
            'bc_outer_points_t': bc_outer_points_t,
            'bc_outer_normals_t': bc_outer_normals_t,
            'data_points_t': data_points_t,
            'data_values_t': data_values_t,
            'num_data_points': num_data_points,
        })

    net = rbf_net.PINN_module(n_in, n_out, n_neu_x, n_neu_y, b, c_x, c_y, device, c_a=c_a, n_neu_a=n_neu_a).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    loss_history = {
        'total': [],
        'pde_0': [],
        'pde_1': [],
        'bc_inner_0': [],
        'bc_inner_1': [],
        'bc_outer_0': [],
        'bc_outer_1': [],
        'data_loss': []
    }

    print("\nStarting multi-AoA joint training...")
    start_time = time.time()
    num_cases = len(case_infos)

    for iteration in range(iterations):
        net.train()
        optimizer.zero_grad()

        loss_pde0 = torch.tensor(0.0, device=device)
        loss_pde1 = torch.tensor(0.0, device=device)
        loss_bc_inner0 = torch.tensor(0.0, device=device)
        loss_bc_inner1 = torch.tensor(0.0, device=device)
        loss_bc_outer0 = torch.tensor(0.0, device=device)
        loss_bc_outer1 = torch.tensor(0.0, device=device)
        loss_data = torch.tensor(0.0, device=device)

        for info in case_infos:
            y_domain = net(info['domain_points_t'])
            pde_E = pde_residual(info['domain_points_t'], y_domain, k0)
            loss_pde0 = loss_pde0 + torch.mean(pde_E[0] ** 2)
            loss_pde1 = loss_pde1 + torch.mean(pde_E[1] ** 2)

            y_inner = net(info['bc_inner_points_t'])
            incident_field = np.exp(1j * k0 * info['bc_inner_points'][:, 0:1])
            incident_field_real_t = torch.tensor(np.real(incident_field), dtype=torch.float32, device=device)
            incident_field_imag_t = torch.tensor(np.imag(incident_field), dtype=torch.float32, device=device)
            loss_bc_inner0 = loss_bc_inner0 + torch.mean((y_inner[:, 0:1] + incident_field_real_t) ** 2)
            loss_bc_inner1 = loss_bc_inner1 + torch.mean((y_inner[:, 1:2] + incident_field_imag_t) ** 2)

            y_outer = net(info['bc_outer_points_t'])
            dy_dn_outer_0 = compute_normal_derivative(y_outer, info['bc_outer_points_t'], info['bc_outer_normals_t'], component=0)
            dy_dn_outer_1 = compute_normal_derivative(y_outer, info['bc_outer_points_t'], info['bc_outer_normals_t'], component=1)
            robin_E_real = -k0 * y_outer[:, 1:2]
            robin_E_imag = k0 * y_outer[:, 0:1]
            loss_bc_outer0 = loss_bc_outer0 + torch.mean((dy_dn_outer_0 - robin_E_real) ** 2)
            loss_bc_outer1 = loss_bc_outer1 + torch.mean((dy_dn_outer_1 - robin_E_imag) ** 2)

            if info['data_points_t'] is not None and info['num_data_points'] > 0:
                y_data = net(info['data_points_t'])
                loss_data = loss_data + torch.mean((y_data[:, 0:2] - info['data_values_t']) ** 2)

        loss_pde0 = loss_pde0 / num_cases
        loss_pde1 = loss_pde1 / num_cases
        loss_bc_inner0 = loss_bc_inner0 / num_cases
        loss_bc_inner1 = loss_bc_inner1 / num_cases
        loss_bc_outer0 = loss_bc_outer0 / num_cases
        loss_bc_outer1 = loss_bc_outer1 / num_cases
        loss_data = loss_data / num_cases

        loss_total = (loss_pde0 + loss_pde1 +
                      weights * loss_bc_inner0 + weights * loss_bc_inner1 +
                      weights * loss_bc_outer0 + weights * loss_bc_outer1 +
                      data_weight * loss_data)

        loss_total.backward()
        optimizer.step()

        loss_history['total'].append(loss_total.item())
        loss_history['pde_0'].append(loss_pde0.item())
        loss_history['pde_1'].append(loss_pde1.item())
        loss_history['bc_inner_0'].append(loss_bc_inner0.item())
        loss_history['bc_inner_1'].append(loss_bc_inner1.item())
        loss_history['bc_outer_0'].append(loss_bc_outer0.item())
        loss_history['bc_outer_1'].append(loss_bc_outer1.item())
        loss_history['data_loss'].append(loss_data.item())

        if iteration % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Iter {iteration:5d} | Total Loss: {loss_total.item():.6e} | "
                  f"PDE: {loss_pde0.item():.3e}, {loss_pde1.item():.3e} | "
                  f"BC_in: {loss_bc_inner0.item():.3e}, {loss_bc_inner1.item():.3e} | "
                  f"BC_out: {loss_bc_outer0.item():.3e}, {loss_bc_outer1.item():.3e} | "
                  f"Data: {loss_data.item():.3e} | Time: {elapsed:.1f}s")

    print(f"\nTraining completed!")
    print(f"Total time: {time.time() - start_time:.1f}s")

    save_results(net, loss_history, case_infos)
    return net, loss_history


def save_results(net, loss_history, case_infos):
    """Save training results and visualizations"""

    # Create output directory
    save_dir = os.path.join(BASE_DIR, 'results')
    os.makedirs(save_dir, exist_ok=True)

    # Save model
    torch.save(net.state_dict(), os.path.join(save_dir, 'model.pt'))
    print(f"Model saved to {os.path.join(save_dir, 'model.pt')}")

    save_loss_history_plots(loss_history, save_dir)

    # Visualize/export predictions for all evaluation angles (train + unseen)
    for case in EVAL_CASES:
        aoa_norm = case['aoa_deg'] / AOA_SCALE_DEG
        vertices = load_transform_save_airfoil(case)
        outer = RectangleGeometry(-length_x / 2, length_x / 2, -length_y / 2, length_y / 2)
        inner = Polygon(vertices)
        geom = GeometryDifference(outer, inner)
        visualize_prediction_only(net, geom, aoa_norm, case['aoa_deg'], case['tag'])

    generate_comparison_figures(save_dir)


def generate_comparison_figures(results_dir):
    """Generate comparison_multi_aoa figures after predictions are saved."""
    compare_script = os.path.join(BASE_DIR, 'plot_pre+data_compare.py')
    script_globals = runpy.run_path(compare_script)
    generate_fn = script_globals['generate_all_comparisons']
    generate_fn(
        results_dir=results_dir,
        numerical_data_dir=NUMERICAL_DATA_DIR,
        numerical_filename_builder=lambda deg_str: f'n0009sm-{deg_str}_transformed_code.txt',
        output_dir=os.path.join(results_dir, 'comparison_multi_aoa'),
    )


def _plot_data_loss(ax, loss_history):
    if len(loss_history['data_loss']) > 0 and max(loss_history['data_loss']) > 0:
        ax.semilogy(loss_history['data_loss'], label='Data Loss', linewidth=2.0)
        ax.legend(fontsize=12)
    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=14, fontweight='bold')
    ax.set_title('Data Losses', fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=12)
    ax.grid(True)


def save_loss_history_plots(loss_history, save_dir):
    """Save the original full loss figure and the simplified loss figure."""
    np.savez(os.path.join(save_dir, 'loss_history.npz'), **loss_history)
    print(f"Loss history raw data saved to {os.path.join(save_dir, 'loss_history.npz')}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    axes[0].semilogy(loss_history['total'], label='Total Loss')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].semilogy(loss_history['pde_0'], label='PDE Real')
    axes[1].semilogy(loss_history['pde_1'], label='PDE Imag')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('PDE Losses')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].semilogy(loss_history['bc_inner_0'], label='BC Inner Real')
    axes[2].semilogy(loss_history['bc_inner_1'], label='BC Inner Imag')
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('Inner Boundary Losses')
    axes[2].legend()
    axes[2].grid(True)

    axes[3].semilogy(loss_history['bc_outer_0'], label='BC Outer Real')
    axes[3].semilogy(loss_history['bc_outer_1'], label='BC Outer Imag')
    axes[3].set_xlabel('Iteration')
    axes[3].set_ylabel('Loss')
    axes[3].set_title('Outer Boundary Losses')
    axes[3].legend()
    axes[3].grid(True)

    _plot_data_loss(axes[4], loss_history)
    axes[5].axis('off')

    fig.tight_layout()
    loss_history_path = os.path.join(save_dir, 'loss_history.png')
    fig.savefig(loss_history_path, dpi=150)
    print(f"Loss history saved to {loss_history_path}")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    axes[0].semilogy(loss_history['total'], label='Total Loss', linewidth=2.0)
    axes[0].set_xlabel('Iteration', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Loss', fontsize=14, fontweight='bold')
    axes[0].set_title('Total Loss', fontsize=18, fontweight='bold')
    axes[0].legend(fontsize=12)
    axes[0].tick_params(axis='both', labelsize=12)
    axes[0].grid(True)

    axes[1].semilogy(loss_history['pde_0'], label='PDE Real', linewidth=2.0)
    axes[1].semilogy(loss_history['pde_1'], label='PDE Imag', linewidth=2.0)
    axes[1].set_xlabel('Iteration', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Loss', fontsize=14, fontweight='bold')
    axes[1].set_title('PDE Losses', fontsize=18, fontweight='bold')
    axes[1].legend(fontsize=12)
    axes[1].tick_params(axis='both', labelsize=12)
    axes[1].grid(True)

    _plot_data_loss(axes[2], loss_history)

    fig.tight_layout()
    loss_history_new_path = os.path.join(save_dir, 'loss_history_new.png')
    fig.savefig(loss_history_new_path, dpi=150)
    print(f"Simplified loss history saved to {loss_history_new_path}")
    plt.close(fig)


def _render_prediction_figure(X_viz, Y_viz, u_total, inner_geom, aoa_deg, fig_path):
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    im = ax.contourf(X_viz, Y_viz, np.abs(u_total), levels=50, cmap='jet')
    ax.set_title(f'Total Field Magnitude (AoA={aoa_deg:.1f} deg)', fontsize=16, fontweight='bold')
    ax.set_xlabel('x', fontsize=14)
    ax.set_ylabel('y', fontsize=14)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.5%", pad=0.10)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('|E|', fontsize=14)

    _add_geometry_patch(ax, inner_geom)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3, linestyle='--')

    fig.tight_layout()
    fig.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def visualize_prediction_only(net, geom, aoa_norm, aoa_deg, tag):
    """Visualize only predicted solution without analytical comparison"""

    # Create fine grid for visualization
    n_viz = 100
    x_viz = np.linspace(-length_x / 2, length_x / 2, n_viz)
    y_viz = np.linspace(-length_y / 2, length_y / 2, n_viz)
    X_viz, Y_viz = np.meshgrid(x_viz, y_viz)
    points_viz = np.stack([X_viz.flatten(), Y_viz.flatten()], axis=1)

    inner_geom = geom.geom_b  # 获取内部几何体
    outer_geom = geom.geom_a  # 获取外部几何体
    mask = np.logical_not(inner_geom.inside(points_viz))
    points_viz_filtered = points_viz[mask]

    # Get predictions
    net.eval()
    with torch.no_grad():
        points_viz_model = append_aoa_column(points_viz_filtered, aoa_norm)
        points_viz_t = torch.tensor(points_viz_model, dtype=torch.float32, device=device)
        y_pred = net(points_viz_t).cpu().numpy()

    # Extract real and imaginary parts
    u_pred_real = y_pred[:, 0]
    u_pred_imag = y_pred[:, 1]

    # Get geometry information string
    def get_geometry_info(geometry, label):
        """Generate geometry information string"""
        info = f"# {label}:\n"
        if isinstance(geometry, RectangleGeometry):
            info += f"#   Type: Rectangle\n"
            info += f"#   xmin={geometry.xmin}, xmax={geometry.xmax}\n"
            info += f"#   ymin={geometry.ymin}, ymax={geometry.ymax}\n"
        elif isinstance(geometry, Polygon):
            info += f"#   Type: Polygon\n"
            info += f"#   num_vertices={geometry.nvertices}\n"
            info += f"#   vertices={geometry.vertices.tolist()}\n"
        else:
            info += f"#   Type: {type(geometry).__name__}\n"
        return info

    # Save prediction data to txt file
    output_file = os.path.join(BASE_DIR, 'results', f'prediction_data_{tag}.txt')
    with open(output_file, 'w') as f:
        f.write("# Predicted scattered field data\n")
        f.write("#" + "=" * 60 + "\n")
        f.write(get_geometry_info(outer_geom, "Outer Geometry"))
        f.write(get_geometry_info(inner_geom, "Inner Geometry (Scatterer)"))
        f.write("#" + "=" * 60 + "\n")
        f.write(f"# Wave number k0: {k0}\n")
        f.write(f"# AoA (degree): {aoa_deg}\n")
        f.write(f"# AoA normalized: {aoa_norm}\n")
        f.write(f"# Total points: {len(points_viz_filtered)}\n")
        f.write("# Format: x, y, real_part, imag_part\n")
        f.write("#" + "=" * 60 + "\n")
        for i in range(len(points_viz_filtered)):
            f.write(f"{points_viz_filtered[i, 0]:.6e}\t{points_viz_filtered[i, 1]:.6e}\t"
                    f"{u_pred_real[i]:.6e}\t{u_pred_imag[i]:.6e}\n")
    print(f"[{tag}] Prediction data saved to {output_file} ({len(points_viz_filtered)} points)")

    # Create full grids with NaN for interior points
    u_pred_real_grid = np.full(X_viz.shape, np.nan)
    u_pred_imag_grid = np.full(X_viz.shape, np.nan)

    u_pred_real_grid[mask.reshape(X_viz.shape)] = u_pred_real
    u_pred_imag_grid[mask.reshape(X_viz.shape)] = u_pred_imag

    # Compute total field (scattered + incident)
    incident_wave_grid = np.exp(1j * k0 * X_viz)
    u_total = (u_pred_real_grid + 1j * u_pred_imag_grid) + incident_wave_grid

    fig_path = os.path.join(BASE_DIR, 'results', f'prediction_visualization_{tag}.png')
    _render_prediction_figure(X_viz, Y_viz, u_total, inner_geom, aoa_deg, fig_path)
    print(f"[{tag}] Prediction visualization saved to {fig_path}")


def _parse_prediction_header(txt_path):
    """Parse geometry and AoA metadata from a saved prediction txt file."""
    header_lines = []
    with open(txt_path, 'r') as f:
        for line in f:
            if not line.startswith('#'):
                break
            header_lines.append(line.strip())

    aoa_deg = None
    vertices = None
    for line in header_lines:
        if line.startswith('# AoA (degree):'):
            aoa_deg = float(line.split(':', 1)[1].strip())
        elif line.startswith('#   vertices='):
            vertices = np.array(ast.literal_eval(line.split('=', 1)[1].strip()), dtype=np.float64)

    if aoa_deg is None:
        raise ValueError(f"Cannot parse AoA from {txt_path}")
    if vertices is None:
        raise ValueError(f"Cannot parse polygon vertices from {txt_path}")

    return aoa_deg, Polygon(vertices)


def regenerate_prediction_visualizations_from_saved_results(results_dir=None):
    """Redraw prediction visualizations from existing prediction_data_*.txt files."""
    if results_dir is None:
        results_dir = os.path.join(BASE_DIR, 'results')

    txt_paths = sorted(glob.glob(os.path.join(results_dir, 'prediction_data_*.txt')))
    if not txt_paths:
        raise FileNotFoundError(f"No prediction_data_*.txt files found in {results_dir}")

    for txt_path in txt_paths:
        tag = os.path.splitext(os.path.basename(txt_path))[0].replace('prediction_data_', '')
        aoa_deg, inner_geom = _parse_prediction_header(txt_path)

        data = np.loadtxt(txt_path, comments='#')
        x = data[:, 0]
        y = data[:, 1]
        u_pred_real = data[:, 2]
        u_pred_imag = data[:, 3]

        x_unique = np.unique(x)
        y_unique = np.unique(y)
        X_viz, Y_viz = np.meshgrid(x_unique, y_unique)

        u_pred_real_grid = np.full(X_viz.shape, np.nan)
        u_pred_imag_grid = np.full(X_viz.shape, np.nan)

        x_index = {val: idx for idx, val in enumerate(x_unique)}
        y_index = {val: idx for idx, val in enumerate(y_unique)}
        for px, py, real_val, imag_val in zip(x, y, u_pred_real, u_pred_imag):
            iy = y_index[py]
            ix = x_index[px]
            u_pred_real_grid[iy, ix] = real_val
            u_pred_imag_grid[iy, ix] = imag_val

        incident_wave_grid = np.exp(1j * k0 * X_viz)
        u_total = (u_pred_real_grid + 1j * u_pred_imag_grid) + incident_wave_grid

        fig_path = os.path.join(results_dir, f'prediction_visualization_{tag}.png')
        _render_prediction_figure(X_viz, Y_viz, u_total, inner_geom, aoa_deg, fig_path)
        print(f"[{tag}] Redrawn prediction visualization saved to {fig_path}")


def regenerate_loss_history_new_from_saved_results(results_dir=None):
    """Redraw simplified loss figure from raw saved loss history only."""
    if results_dir is None:
        results_dir = os.path.join(BASE_DIR, 'results')

    loss_history_path = os.path.join(results_dir, 'loss_history.npz')
    if not os.path.exists(loss_history_path):
        raise FileNotFoundError(
            f"Missing raw loss history: {loss_history_path}. "
            "Cannot truthfully redraw loss_history_new.png without saved loss arrays."
        )

    with np.load(loss_history_path, allow_pickle=False) as history_data:
        loss_history = {key: history_data[key] for key in history_data.files}

    save_loss_history_plots(loss_history, results_dir)
    return True


def _add_geometry_patch(ax, geometry):
    """根据几何类型添加可视化patch"""

    if isinstance(geometry, RectangleGeometry):
        # 矩形
        width = geometry.xmax - geometry.xmin
        height = geometry.ymax - geometry.ymin
        rect = Rectangle((geometry.xmin, geometry.ymin), width, height,
                         facecolor='white', fill=True, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)

    elif isinstance(geometry, Polygon):
        # 多边形
        # 确保顶点闭合（首尾相接）
        vertices_closed = np.vstack([geometry.vertices, geometry.vertices[0]])
        poly = MplPolygon(vertices_closed,
                          facecolor='white', fill=True, edgecolor='black', linewidth=1.5,
                          closed=True)
        ax.add_patch(poly)

    else:
        # 未知几何类型，尝试绘制边界点
        try:
            boundary_pts = geometry.random_boundary_points(100)
            ax.plot(boundary_pts[:, 0], boundary_pts[:, 1], 'k-', linewidth=1.5)
        except:
            print(f"Warning: Cannot visualize geometry type {type(geometry).__name__}")


def load_and_visualize():
    """Load existing model and visualize results"""
    print("Loading existing model for visualization...")
    # Setup geometry (must match training setup)
    vertices = [[1, 0], [1 / 2, np.sqrt(3) / 2], [-1 / 2, np.sqrt(3) / 2], [-1, 0], [-1 / 2, -np.sqrt(3) / 2],
                [1 / 2, -np.sqrt(3) / 2]]
    # vertices = [
    #     [0.000000, -0.618034],
    #     [-0.138757, -0.190983],
    #     [-0.587785, -0.190983],
    #     [-0.224514, 0.072949],
    #     [-0.363271, 0.500000],
    #     [0.000000, 0.236068],
    #     [0.363271, 0.500000],
    #     [0.224514, 0.072949],
    #     [0.587785, -0.190983],
    #     [0.138757, -0.190983]
    # ]
    outer = RectangleGeometry(-length_x / 2, length_x / 2, -length_y / 2, length_y / 2)
    inner = Polygon(vertices)
    geom = GeometryDifference(outer, inner)

    net = rbf_net.PINN_module(n_in, n_out, n_neu_x, n_neu_y, b, c_x, c_y, device, c_a=c_a, n_neu_a=n_neu_a).to(device)

    # Load model parameters
    model_path = os.path.join(BASE_DIR, 'results', 'model.pt')

    if os.path.exists(model_path):
        net.load_state_dict(torch.load(model_path, map_location=device))
        visualize_prediction_only(net, geom, AOA_NORM, AOA_DEG, 'legacy')
    else:
        print(f"Error: Model not found at {model_path}")

    return net


if __name__ == '__main__':
    print("=" * 80)
    print("Pure PyTorch Helmholtz Scattering Solver")
    print("=" * 80)

    if TRAIN_MODEL:
        print("\n训练模式：开始训练新模型...")
        net, history = train_model()
    else:
        print("\n可视化模式：加载已有模型...")
        net = load_and_visualize()
