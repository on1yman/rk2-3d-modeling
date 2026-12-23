import csv
import math
from pathlib import Path
import numpy as np


class ObjBuilder:
    def __init__(self):
        self.vertices = []
        self.groups = []

    def add_vertex(self, x, y, z):
        self.vertices.append((float(x), float(y), float(z)))
        return len(self.vertices)

    def add_faces(self, group_name, faces):
        self.groups.append((group_name, faces))

    def add_box(self, group_name, cx, cy, cz, sx, sy, sz, rot_y=0.0):
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        local = [
            (-hx, -hy, -hz), ( hx, -hy, -hz), ( hx,  hy, -hz), (-hx,  hy, -hz),
            (-hx, -hy,  hz), ( hx, -hy,  hz), ( hx,  hy,  hz), (-hx,  hy,  hz),
        ]
        ca, sa = math.cos(rot_y), math.sin(rot_y)
        idx = []
        for x, y, z in local:
            xr = x * ca + z * sa + cx
            zr = -x * sa + z * ca + cz
            idx.append(self.add_vertex(xr, y + cy, zr))
        quads = [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
        ]
        faces = []
        for a, b, c, d in quads:
            faces.append((idx[a], idx[b], idx[c]))
            faces.append((idx[a], idx[c], idx[d]))
        self.add_faces(group_name, faces)

    def add_frustum(self, group_name, cx, y0, cz, r0, y1, r1, segments=12, cap_bottom=True, cap_top=True):
        ring0, ring1 = [], []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            ca, sa = math.cos(ang), math.sin(ang)
            ring0.append(self.add_vertex(cx + r0 * ca, y0, cz - r0 * sa))
            ring1.append(self.add_vertex(cx + r1 * ca, y1, cz - r1 * sa))
        faces = []
        for i in range(segments):
            j = (i + 1) % segments
            if r1 > 1e-6:
                faces.append((ring0[i], ring0[j], ring1[j]))
                faces.append((ring0[i], ring1[j], ring1[i]))
            else:
                faces.append((ring0[i], ring0[j], ring1[i]))
        if cap_bottom and r0 > 1e-6:
            c0 = self.add_vertex(cx, y0, cz)
            for i in range(segments):
                j = (i + 1) % segments
                faces.append((c0, ring0[j], ring0[i]))
        if cap_top and r1 > 1e-6:
            c1 = self.add_vertex(cx, y1, cz)
            for i in range(segments):
                j = (i + 1) % segments
                faces.append((c1, ring1[i], ring1[j]))
        self.add_faces(group_name, faces)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for x, y, z in self.vertices:
                f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            for group_name, faces in self.groups:
                f.write(f"g {group_name}\n")
                for a, b, c in faces:
                    f.write(f"f {a} {b} {c}\n")


def island_height(x, z):
    r = math.sqrt((x / 19.0) ** 2 + (z / 16.0) ** 2)
    base = 4.2 * math.exp(-1.55 * r * r)
    r1 = ((x + 7.5) ** 2 + (z + 4.0) ** 2) / 44.0
    peak1 = 11.8 * math.exp(-r1)
    r2 = ((x + 0.5) ** 2 + (z + 8.0) ** 2) / 34.0
    peak2 = 8.4 * math.exp(-r2)
    r3 = ((x - 8.8) ** 2 + (z - 1.5) ** 2) / 26.0
    cliff = 4.1 * math.exp(-r3)
    detail = 0.32 * math.sin(x * 0.35) * math.cos(z * 0.35)
    return base + peak1 + peak2 + cliff + detail - 0.85


def generate_landscape(path):
    obj = ObjBuilder()

    coords_inner = np.linspace(-28.0, 28.0, 17)
    coords = np.concatenate([
        np.array([-180.0, -90.0, -48.0]),
        coords_inner,
        np.array([48.0, 90.0, 180.0]),
    ])
    n = len(coords) - 1

    vgrid = np.zeros((n + 1, n + 1), dtype=int)
    hgrid = np.zeros((n + 1, n + 1), dtype=float)
    for iz in range(n + 1):
        for ix in range(n + 1):
            x, z = float(coords[ix]), float(coords[iz])
            h = island_height(x, z)
            if h < 0.0:
                h = 0.06 * math.sin(x * 0.25 + z * 0.2) if abs(x) < 40 and abs(z) < 40 else 0.0
            hgrid[iz, ix] = h
            vgrid[iz, ix] = obj.add_vertex(x, h, z)

    buckets = {"water": [], "sand": [], "grass": [], "mountain": [], "snow": []}
    for iz in range(n):
        for ix in range(n):
            v00 = vgrid[iz, ix]
            v10 = vgrid[iz, ix + 1]
            v01 = vgrid[iz + 1, ix]
            v11 = vgrid[iz + 1, ix + 1]
            tris = [
                (v00, v01, v11, (hgrid[iz, ix] + hgrid[iz + 1, ix] + hgrid[iz + 1, ix + 1]) / 3.0),
                (v00, v11, v10, (hgrid[iz, ix] + hgrid[iz + 1, ix + 1] + hgrid[iz, ix + 1]) / 3.0),
            ]
            for a, b, c, avg_h in tris:
                if avg_h <= 0.14:
                    buckets["water"].append((a, b, c))
                elif avg_h <= 1.35:
                    buckets["sand"].append((a, b, c))
                elif avg_h <= 5.6:
                    buckets["grass"].append((a, b, c))
                elif avg_h <= 10.5:
                    buckets["mountain"].append((a, b, c))
                else:
                    buckets["snow"].append((a, b, c))

    for gname, flist in buckets.items():
        if flist:
            obj.add_faces(gname, flist)

    # Маяк
    lx, lz = 8.8, 1.5
    ly = max(island_height(lx, lz) - 0.6, 2.0)
    obj.add_frustum("lighthouse_base", lx, ly - 1.2, lz, 2.3, ly + 0.6, 2.1, segments=10)
    tiers = [
        ("lighthouse_white", 0.6, 2.5, 1.75, 1.58),
        ("lighthouse_red",   2.5, 4.4, 1.58, 1.42),
        ("lighthouse_white", 4.4, 6.3, 1.42, 1.26),
        ("lighthouse_red",   6.3, 8.2, 1.26, 1.10),
        ("lighthouse_white", 8.2, 9.8, 1.10, 0.98),
    ]
    for gname, dy0, dy1, r0, r1 in tiers:
        obj.add_frustum(gname, lx, ly + dy0, lz, r0, ly + dy1, r1, segments=10, cap_bottom=False, cap_top=False)
    obj.add_frustum("lighthouse_dark", lx, ly + 9.8, lz, 1.35, ly + 10.2, 1.35, segments=10)
    obj.add_frustum("lighthouse_lamp", lx, ly + 10.2, lz, 0.85, ly + 11.7, 0.85, segments=10)
    obj.add_frustum("lighthouse_red",  lx, ly + 11.7, lz, 1.15, ly + 13.3, 0.0,  segments=10, cap_top=False)

    # Дом смотрителя
    hx, hz = 4.5, 4.2
    hy = max(island_height(hx, hz) - 0.4, 1.5)
    obj.add_box("house_wall", hx, hy + 1.0, hz, 3.2, 2.2, 2.4, rot_y=0.35)
    obj.add_frustum("house_roof", hx, hy + 2.1, hz, 2.35, hy + 3.5, 0.0, segments=4, cap_top=False)

    # Причал
    px, pz = 14.5, 9.8
    obj.add_box("pier", px, 0.65, pz, 8.0, 0.25, 2.0, rot_y=-0.35)
    for dx in (-2.6, 0.0, 2.6):
        ca, sa = math.cos(-0.35), math.sin(-0.35)
        obj.add_box("pier", px + dx * ca, 0.0, pz - dx * sa, 0.28, 1.3, 0.28)

    # Деревья
    tree_spots = [(-3.5, 6.2, 1.0), (-5.8, 4.5, 1.15), (-1.2, 7.8, 0.9), (1.0, 6.5, 0.85), (10.5, -2.8, 1.0)]
    for tx, tz, sc in tree_spots:
        ty = island_height(tx, tz) - 0.15
        obj.add_frustum("trunk", tx, ty, tz, 0.22 * sc, ty + 1.1 * sc, 0.16 * sc, segments=6)
        obj.add_frustum("tree",  tx, ty + 0.9 * sc, tz, 1.15 * sc, ty + 3.2 * sc, 0.0, segments=7, cap_top=False)

    obj.save(path)


def generate_trajectory(path, num_steps=120, dt=0.1):
    rows = []
    for i in range(num_steps + 1):
        t = round(i * dt, 3)
        phase = 2.0 * math.pi * i / num_steps

        a, b = 17.5, 14.0
        obj_x = 1.5 + a * math.cos(phase)
        obj_z = 2.0 + b * math.sin(phase)
        obj_y = 14.8 + 3.0 * math.sin(2.0 * phase + 0.4)

        vx = -a * math.sin(phase)
        vz =  b * math.cos(phase)
        vy =  6.0 * math.cos(2.0 * phase + 0.4)

        horiz = math.hypot(vx, vz)
        obj_ry = math.degrees(math.atan2(vx, vz))
        obj_rx = math.degrees(-math.atan2(vy, horiz))

        ax_acc = -a * math.cos(phase)
        az_acc = -b * math.sin(phase)
        turn_factor = (vx * az_acc - vz * ax_acc) / (horiz ** 3 + 1e-6)
        obj_rz = max(-38.0, min(38.0, -turn_factor * 420.0 + 5.0 * math.sin(phase)))

        # Замкнутая траектория источника света для бесшовного повтора
        light_x = 58.0 * math.cos(phase - 0.4)
        light_y = 34.0 + 14.0 * math.sin(phase)
        light_z = 38.0 * math.sin(phase - 0.4) + 22.0

        cam_ang = 0.30 * math.sin(phase)
        cam_dist = 42.5 - 3.5 * math.cos(phase)
        cam_x = 2.5 + cam_dist * math.sin(cam_ang)
        cam_z = 3.5 + cam_dist * math.cos(cam_ang)
        cam_y = 21.0 + 2.8 * math.sin(phase + 0.5)

        tx = 0.68 * 2.0 + 0.32 * obj_x
        ty = 0.68 * 7.2 + 0.32 * obj_y
        tz = 0.68 * 1.5 + 0.32 * obj_z

        dx, dy, dz = tx - cam_x, ty - cam_y, tz - cam_z
        dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / dlen, dy / dlen, dz / dlen

        cam_rx = math.degrees(math.asin(max(-1.0, min(1.0, dy))))
        cam_ry = math.degrees(math.atan2(-dx, -dz))
        cam_rz = 1.8 * math.sin(phase)

        rows.append({
            "step": i,
            "t": f"{t:.3f}",
            "obj_x": f"{obj_x:.3f}",
            "obj_y": f"{obj_y:.3f}",
            "obj_z": f"{obj_z:.3f}",
            "obj_rx": f"{obj_rx:.3f}",
            "obj_ry": f"{obj_ry:.3f}",
            "obj_rz": f"{obj_rz:.3f}",
            "light_x": f"{light_x:.3f}",
            "light_y": f"{light_y:.3f}",
            "light_z": f"{light_z:.3f}",
            "cam_x": f"{cam_x:.3f}",
            "cam_y": f"{cam_y:.3f}",
            "cam_z": f"{cam_z:.3f}",
            "cam_rx": f"{cam_rx:.3f}",
            "cam_ry": f"{cam_ry:.3f}",
            "cam_rz": f"{cam_rz:.3f}",
        })

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    landscape_path = root / "models" / "island_landscape.obj"
    trajectory_path = root / "data" / "trajectory.csv"

    generate_landscape(landscape_path)
    generate_trajectory(trajectory_path)
    print(f"Ландшафт сохранён: {landscape_path}")
    print(f"Временная сетка сохранена: {trajectory_path}")


if __name__ == "__main__":
    main()
