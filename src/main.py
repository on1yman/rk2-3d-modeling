import csv
import math
from pathlib import Path
import numpy as np
import pygame


ROOT = Path(__file__).resolve().parent.parent
WINDOW_WIDTH, WINDOW_HEIGHT = 960, 600
RENDER_WIDTH, RENDER_HEIGHT = 480, 300
FOV_DEG = 50.0
NEAR = 0.5
TARGET_FPS = 30

GROUP_COLORS = {
    "water": (38, 118, 178),
    "sand": (220, 198, 142),
    "grass": (82, 152, 74),
    "mountain": (128, 122, 116),
    "snow": (238, 243, 250),
    "lighthouse_base": (145, 145, 148),
    "lighthouse_white": (242, 242, 245),
    "lighthouse_red": (205, 56, 48),
    "lighthouse_dark": (62, 66, 74),
    "lighthouse_lamp": (255, 232, 125),
    "house_wall": (235, 225, 205),
    "house_roof": (175, 72, 54),
    "pier": (148, 108, 68),
    "trunk": (110, 74, 46),
    "tree": (48, 118, 56),
    "fuselage": (244, 244, 248),
    "wing": (218, 52, 46),
    "tail": (218, 52, 46),
    "cockpit": (48, 105, 155),
    "nose": (72, 78, 88),
    "propeller": (42, 46, 54),
}


def load_obj(path):
    vertices = []
    faces = []
    colors = []
    current_group = "default"

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] in ("g", "o", "usemtl"):
                current_group = parts[1] if len(parts) > 1 else "default"
            elif parts[0] == "f":
                idx = [int(p.split("/")[0]) - 1 for p in parts[1:]]
                color = GROUP_COLORS.get(current_group, (190, 190, 190))
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
                    colors.append(color)

    return (
        np.array(vertices, dtype=np.float32),
        np.array(faces, dtype=np.int32),
        np.array(colors, dtype=np.float32),
    )


def load_trajectory(path):
    cols = [
        "t",
        "obj_x", "obj_y", "obj_z",
        "obj_rx", "obj_ry", "obj_rz",
        "light_x", "light_y", "light_z",
        "cam_x", "cam_y", "cam_z",
        "cam_rx", "cam_ry", "cam_rz",
    ]
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append([float(row[c]) for c in cols])
    return np.array(rows, dtype=np.float64)


def sample_pose(samples, elapsed_s):
    duration = samples[-1, 0] - samples[0, 0]
    t = samples[0, 0] + (elapsed_s % duration)
    idx = min(int(np.searchsorted(samples[:, 0], t, side="right")) - 1, len(samples) - 2)
    idx = max(0, idx)
    left = samples[idx]
    right = samples[idx + 1]
    dt = right[0] - left[0]
    alpha = (t - left[0]) / dt if dt > 1e-9 else 0.0

    pose = left + alpha * (right - left)
    for start in (4, 13):
        sl = slice(start, start + 3)
        diff = (right[sl] - left[sl] + 180.0) % 360.0 - 180.0
        pose[sl] = left[sl] + alpha * diff
    return pose


def rotation_matrix(rx_deg, ry_deg, rz_deg):
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return Ry @ Rx @ Rz


def clip_triangle_near(p0, p1, p2, near):
    pts = (p0, p1, p2)
    inside = (p0[2] <= -near, p1[2] <= -near, p2[2] <= -near)
    count = inside[0] + inside[1] + inside[2]
    if count == 0:
        return []
    if count == 3:
        return [(p0, p1, p2)]

    def intersect(a, b):
        t = (-near - a[2]) / (b[2] - a[2])
        return a + t * (b - a)

    out = []
    for i in range(3):
        cp, np_ = pts[i], pts[(i + 1) % 3]
        ci, ni = inside[i], inside[(i + 1) % 3]
        if ci:
            out.append(cp)
            if not ni:
                out.append(intersect(cp, np_))
        elif ni:
            out.append(intersect(cp, np_))

    if len(out) == 3:
        return [(out[0], out[1], out[2])]
    if len(out) == 4:
        return [(out[0], out[1], out[2]), (out[0], out[2], out[3])]
    return []


def edge_fn(a, b, x, y):
    return (b[..., 0] - a[..., 0]) * (y - a[..., 1]) - (b[..., 1] - a[..., 1]) * (x - a[..., 0])


def rasterize_single(fb, zbuf, pts, color):
    h, w = zbuf.shape
    xmin = max(0, int(math.floor(pts[:, 0].min())))
    xmax = min(w - 1, int(math.ceil(pts[:, 0].max())))
    ymin = max(0, int(math.floor(pts[:, 1].min())))
    ymax = min(h - 1, int(math.ceil(pts[:, 1].max())))
    if xmin > xmax or ymin > ymax:
        return

    area = edge_fn(pts[0], pts[1], pts[2, 0], pts[2, 1])
    if abs(area) < 1e-7:
        return

    inv_area = np.float32(1.0 / area)
    x = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :] + np.float32(0.5)
    y = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None] + np.float32(0.5)

    w0 = edge_fn(pts[1], pts[2], x, y) * inv_area
    w1 = edge_fn(pts[2], pts[0], x, y) * inv_area
    w2 = np.float32(1.0) - w0 - w1

    inv_z = w0 * pts[0, 2] + w1 * pts[1, 2] + w2 * pts[2, 2]
    z_region = zbuf[ymin:ymax + 1, xmin:xmax + 1]
    mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (inv_z > z_region)
    if np.any(mask):
        z_region[mask] = inv_z[mask]
        fb[ymin:ymax + 1, xmin:xmax + 1][mask] = color


def rasterize_batch(fb, zbuf, pts, colors, lower, upper, bw, bh):
    p0 = pts[:, 0, None, None, :]
    p1 = pts[:, 1, None, None, :]
    p2 = pts[:, 2, None, None, :]

    area = edge_fn(p0, p1, p2[..., 0], p2[..., 1])
    valid_area = np.abs(area) >= 1e-7
    inv_area = np.where(valid_area, 1.0 / np.where(valid_area, area, 1.0), 0.0).astype(np.float32)

    x = lower[:, 0, None, None].astype(np.float32) + (np.arange(bw, dtype=np.float32) + 0.5)[None, None, :]
    y = lower[:, 1, None, None].astype(np.float32) + (np.arange(bh, dtype=np.float32) + 0.5)[None, :, None]

    w0 = edge_fn(p1, p2, x, y) * inv_area
    w1 = edge_fn(p2, p0, x, y) * inv_area
    w2 = np.float32(1.0) - w0 - w1

    inside = (
        valid_area
        & (w0 >= -1e-6)
        & (w1 >= -1e-6)
        & (w2 >= -1e-6)
        & (x <= upper[:, 0, None, None] + 0.5)
        & (y <= upper[:, 1, None, None] + 0.5)
    )
    tri_idx, ry, rx = np.nonzero(inside)
    if len(tri_idx) == 0:
        return

    px = lower[tri_idx, 0] + rx
    py = lower[tri_idx, 1] + ry
    inv_z = (
        w0[tri_idx, ry, rx] * pts[tri_idx, 0, 2]
        + w1[tri_idx, ry, rx] * pts[tri_idx, 1, 2]
        + w2[tri_idx, ry, rx] * pts[tri_idx, 2, 2]
    ).astype(np.float32)

    vis = inv_z > zbuf[py, px]
    if not np.any(vis):
        return
    tri_idx, px, py, inv_z = tri_idx[vis], px[vis], py[vis], inv_z[vis]

    np.maximum.at(zbuf, (py, px), inv_z)
    nearest = inv_z == zbuf[py, px]
    fb[py[nearest], px[nearest]] = colors[tri_idx[nearest]]


def draw_triangles(fb, zbuf, pts, colors):
    if len(pts) == 0:
        return
    h, w = zbuf.shape
    lower = np.maximum(np.floor(pts[:, :, :2].min(axis=1)), 0).astype(np.int32)
    upper = np.minimum(np.ceil(pts[:, :, :2].max(axis=1)), [w - 1, h - 1]).astype(np.int32)
    sizes = upper - lower + 1
    valid = (sizes[:, 0] > 0) & (sizes[:, 1] > 0)
    bw = sizes[:, 0]
    bh = sizes[:, 1]

    rem = valid.copy()
    for max_w, max_h in ((8, 8), (16, 16), (32, 16), (32, 32), (64, 32)):
        sel = rem & (bw <= max_w) & (bh <= max_h)
        if np.any(sel):
            use_w = int(bw[sel].max())
            use_h = int(bh[sel].max())
            rasterize_batch(fb, zbuf, pts[sel], colors[sel], lower[sel], upper[sel], use_w, use_h)
        rem &= ~sel

    for tri, col in zip(pts[rem], colors[rem]):
        rasterize_single(fb, zbuf, tri, col)


def make_sky_background(width, height):
    top = np.array([78.0, 145.0, 212.0], dtype=np.float32)
    horizon = np.array([196.0, 224.0, 245.0], dtype=np.float32)
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = top * (1.0 - t) + horizon * t
    return np.repeat(grad.astype(np.uint8), width, axis=1)


def render_frame(meshes, cam_pos, cam_rot, light_pos, sky_bg, fov_deg=FOV_DEG, near=NEAR):
    h, w = sky_bg.shape[:2]
    fb = sky_bg.copy()
    zbuf = np.zeros((h, w), dtype=np.float32)

    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    light_pos = np.asarray(light_pos, dtype=np.float32)
    R_cam = rotation_matrix(*cam_rot)
    focal = np.float32((h * 0.5) / math.tan(math.radians(fov_deg * 0.5)))
    cx_img = np.float32(w * 0.5)
    cy_img = np.float32(h * 0.5)

    for verts_world, faces, base_colors in meshes:
        v0 = verts_world[faces[:, 0]]
        v1 = verts_world[faces[:, 1]]
        v2 = verts_world[faces[:, 2]]

        normals = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = n_len[:, 0] > 1e-7
        normals = np.divide(normals, n_len, out=np.zeros_like(normals), where=n_len > 1e-7)

        centers = (v0 + v1 + v2) / 3.0
        front = valid & (np.einsum("ij,ij->i", normals, cam_pos - centers) > 0.0)
        if not np.any(front):
            continue

        verts_cam = (verts_world - cam_pos) @ R_cam
        f_vis = faces[front]
        tris_cam = verts_cam[f_vis]

        z_cam = tris_cam[:, :, 2]
        in_front = np.any(z_cam <= -near, axis=1)
        if not np.any(in_front):
            continue

        front_idx = np.nonzero(front)[0][in_front]
        tris_cam = tris_cam[in_front]

        light_vec = light_pos - centers[front_idx]
        l_len = np.linalg.norm(light_vec, axis=1, keepdims=True)
        light_dir = np.divide(light_vec, l_len, out=np.zeros_like(light_vec), where=l_len > 1e-7)
        diffuse = np.clip(np.einsum("ij,ij->i", normals[front_idx], light_dir), 0.0, 1.0)
        intensity = 0.34 + 0.66 * diffuse
        shaded = np.clip(base_colors[front_idx] * intensity[:, None], 0.0, 255.0).astype(np.uint8)

        fully_inside = np.all(tris_cam[:, :, 2] <= -near, axis=1)
        if np.any(fully_inside):
            tc = tris_cam[fully_inside]
            inv_z = -1.0 / tc[:, :, 2]
            proj = np.stack(
                (cx_img + focal * tc[:, :, 0] * inv_z, cy_img - focal * tc[:, :, 1] * inv_z, inv_z),
                axis=2,
            ).astype(np.float32)
            draw_triangles(fb, zbuf, proj, shaded[fully_inside])

        if np.any(~fully_inside):
            for tc, col in zip(tris_cam[~fully_inside], shaded[~fully_inside]):
                for c0, c1, c2 in clip_triangle_near(tc[0], tc[1], tc[2], near):
                    d0, d1, d2 = -c0[2], -c1[2], -c2[2]
                    pts = np.array(
                        [
                            [cx_img + focal * c0[0] / d0, cy_img - focal * c0[1] / d0, 1.0 / d0],
                            [cx_img + focal * c1[0] / d1, cy_img - focal * c1[1] / d1, 1.0 / d1],
                            [cx_img + focal * c2[0] / d2, cy_img - focal * c2[1] / d2, 1.0 / d2],
                        ],
                        dtype=np.float32,
                    )
                    rasterize_single(fb, zbuf, pts, col)

    return fb


def main():
    plane_v, plane_f, plane_c = load_obj(ROOT / "models" / "plane.obj")
    land_v, land_f, land_c = load_obj(ROOT / "models" / "island_landscape.obj")
    samples = load_trajectory(ROOT / "data" / "trajectory.csv")
    sky_bg = make_sky_background(RENDER_WIDTH, RENDER_HEIGHT)

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    surface = pygame.Surface((RENDER_WIDTH, RENDER_HEIGHT))
    clock = pygame.time.Clock()

    elapsed_s = 0.0
    paused = False
    running = True
    last_ticks = pygame.time.get_ticks()

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_RIGHT:
                        elapsed_s += 0.1
                    elif event.key == pygame.K_LEFT:
                        elapsed_s -= 0.1

            now = pygame.time.get_ticks()
            dt = (now - last_ticks) / 1000.0
            last_ticks = now
            if not paused:
                elapsed_s += dt

            pose = sample_pose(samples, elapsed_s)
            obj_pos = pose[1:4].astype(np.float32)
            obj_rot = pose[4:7]
            light_pos = pose[7:10]
            cam_pos = pose[10:13]
            cam_rot = pose[13:16]

            R_obj = rotation_matrix(*obj_rot)
            plane_world = plane_v @ R_obj.T + obj_pos

            frame = render_frame(
                [(land_v, land_f, land_c), (plane_world, plane_f, plane_c)],
                cam_pos,
                cam_rot,
                light_pos,
                sky_bg,
            )

            pygame.surfarray.blit_array(surface, frame.swapaxes(0, 1))
            pygame.transform.smoothscale(surface, (WINDOW_WIDTH, WINDOW_HEIGHT), screen)
            pygame.display.flip()

            fps = clock.get_fps()
            state = "ПАУЗА" if paused else f"{fps:.1f} FPS"
            pygame.display.set_caption(f"3D Scene (PyGame) | t = {pose[0]:.2f} s | {state}")
            clock.tick(TARGET_FPS)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
