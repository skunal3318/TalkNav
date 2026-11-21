#!/usr/bin/env python3
"""Build the TalkNav robot's visual meshes (COLLADA, one file per link).

    pip install manifold3d trimesh pycollada numpy
    python3 tools/build_robot_meshes.py            # writes talknav_description/meshes/*.dae
    python3 tools/build_robot_meshes.py --preview  # also renders docs/media/robot_preview.png (pip install pyrender)

The robot is modelled from solid primitives with real booleans and fillets (manifold3d),
so parts mate exactly: no floating camera, no gaps between mast, neck and head.
All dimensions live in DIMS below and are mirrored in the URDF (xacro properties), and
test/test_robot_model.py checks the two agree.

Geometry is authored in the GROUND frame (z = 0 on the floor, x forward), then each part is
moved into the frame of the link it belongs to before export.
"""
from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "talknav_description" / "meshes"
SEG = 96  # circular segments

# ---------------------------------------------------------------- dimensions (metres)
DIMS = dict(
    footprint_radius=0.20,
    wheel_radius=0.065, wheel_width=0.035, wheel_y=0.17,
    axle_z=0.065,  # base_link origin height = wheel axle
    caster_radius=0.02, caster_x=0.14,
    skirt_z=(0.030, 0.105), bumper_z=(0.105, 0.135), shell_z=(0.135, 0.245),
    lidar_x=0.065, lidar_scan_z=0.286,
    mast_x=-0.115, mast_depth=0.09, mast_width=0.13, mast_top_z=1.00,
    head_z=1.085, head_pitch=0.26,
    camera_forward=0.066,
)

# ---------------------------------------------------------------- palette (linear-ish RGB)
COLORS = {
    "graphite": ((0.13, 0.14, 0.16), 0.25, 20),
    "shell": ((0.90, 0.91, 0.92), 0.35, 40),
    "accent": ((0.95, 0.50, 0.08), 0.30, 30),  # TalkNav orange, same as the web UI robot
    "light": ((0.10, 0.75, 0.95), 0.60, 60),  # status light strip
    "glass": ((0.02, 0.02, 0.03), 0.90, 90),
    "tire": ((0.06, 0.06, 0.06), 0.05, 5),
    "hub": ((0.62, 0.64, 0.67), 0.50, 50),
    "metal": ((0.70, 0.72, 0.75), 0.70, 70),
    "lens": ((0.05, 0.08, 0.15), 0.95, 100),
}


# ---------------------------------------------------------------- helpers
def arc(cx, cy, r, a0, a1, n=12):
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, n)]


def lathe(profile) -> Manifold:
    """Revolve an (r, z) polygon (counter-clockwise) around the z axis."""
    return CrossSection([profile]).revolve(SEG)


def _rr(dx, dy, r) -> CrossSection:
    """Rounded rectangle centred on the origin."""
    pts = []
    for cx, cy, a0 in ((dx / 2 - r, dy / 2 - r, 0), (-dx / 2 + r, dy / 2 - r, math.pi / 2),
                       (-dx / 2 + r, -dy / 2 + r, math.pi), (dx / 2 - r, -dy / 2 + r, 1.5 * math.pi)):
        pts += arc(cx, cy, r, a0, a0 + math.pi / 2, 10)
    return CrossSection([pts])


def rounded_box(sx, sy, sz, r) -> Manifold:
    """Box with all edges rounded (hull of 8 spheres)."""
    pts = []
    for x in (-sx / 2 + r, sx / 2 - r):
        for y in (-sy / 2 + r, sy / 2 - r):
            for z in (-sz / 2 + r, sz / 2 - r):
                pts.append(Manifold.sphere(r, 24).translate((x, y, z)))
    return Manifold.batch_hull(pts)


def cyl_y(r, w, segs=SEG) -> Manifold:
    """Cylinder along y, centred on the origin."""
    return Manifold.cylinder(w, r, r, segs, True).rotate((90, 0, 0))


# ---------------------------------------------------------------- parts (ground frame)
def build() -> dict[str, list[tuple[str, Manifold]]]:
    d = DIMS
    R = d["footprint_radius"]
    az, wr, wy = d["axle_z"], d["wheel_radius"], d["wheel_y"]

    # Wheel wells: an arch around each wheel, open to the outside and to the floor.
    wells = Manifold()
    for s in (1, -1):
        arch = cyl_y(wr + 0.013, 0.12).translate((0, s * (wy + 0.04), az))
        below = Manifold.cube((2 * (wr + 0.013), 0.12, az), True).translate((0, s * (wy + 0.04), az / 2))
        wells = wells + arch + below

    z0, z1 = d["skirt_z"]
    fr = 0.015
    skirt = lathe([(0, z0), (R - 0.008 - fr, z0)] + arc(R - 0.008 - fr, z0 + fr, fr, -math.pi / 2, 0)
                  + [(R - 0.008, z1 + 0.001), (0, z1 + 0.001)]) - wells

    b0, b1 = d["bumper_z"]
    h = (b1 - b0) / 2
    bumper = lathe([(R - 0.03, b0), (R - h, b0)] + arc(R - h, b0 + h, h, -math.pi / 2, math.pi / 2)
                   + [(R - 0.03, b1)]) - wells

    s0, s1 = d["shell_z"]
    tf = 0.03
    rs = R - 0.006
    shell = lathe([(0, s0 - 0.001), (rs, s0 - 0.001), (rs, s1 - tf)]
                  + arc(rs - tf, s1 - tf, tf, 0, math.pi / 2) + [(0, s1)]) - wells
    strip = lathe([(rs - 0.002, 0.200), (rs + 0.0015, 0.200), (rs + 0.0015, 0.206), (rs - 0.002, 0.206)])
    deck = Manifold.cylinder(0.007, 0.150, 0.150, SEG).translate((0, 0, s1 - 0.002))

    # Casters: ball + swivel housing that reaches into the skirt (no gap).
    cr = d["caster_radius"]
    casters = []
    for x in (d["caster_x"], -d["caster_x"]):
        ball = Manifold.sphere(cr, 32).translate((x, 0, cr))
        housing = Manifold.cylinder(0.022, cr + 0.006, cr + 0.004, 48).translate((x, 0, cr + 0.006))
        casters.append((x, ball, housing))

    # Lidar turret.
    lx, lz = d["lidar_x"], d["lidar_scan_z"]
    l_base = Manifold.cylinder(lz - 0.014 - (s1 + 0.004), 0.044, 0.042, SEG).translate((lx, 0, s1 + 0.004))
    l_window = Manifold.cylinder(0.030, 0.038, 0.038, SEG).translate((lx, 0, lz - 0.015))
    l_cap = lathe([(0, lz + 0.014), (0.042, lz + 0.014), (0.042, lz + 0.022), (0.036, lz + 0.029),
                   (0, lz + 0.029)]).translate((lx, 0, 0))

    # Mast: rounded-rect column with a boot at the bottom, a display and an accent band.
    mx, md, mw, mt = d["mast_x"], d["mast_depth"], d["mast_width"], d["mast_top_z"]
    # both start inside the shell so no corner floats above the shell's rounded edge
    col = _rr(md, mw, 0.022).extrude(mt - (s1 - 0.03)).translate((mx, 0, s1 - 0.03))
    # the boot stays below the lidar window so only the column is in the scan plane
    boot = _rr(md + 0.024, mw + 0.024, 0.03).extrude(0.05).translate((mx, 0, s1 - 0.03))
    assert s1 + 0.02 < d["lidar_scan_z"] - 0.015
    band = _rr(md + 0.006, mw + 0.006, 0.025).extrude(0.016).translate((mx, 0, 0.55))
    screen = rounded_box(0.012, mw - 0.024, 0.20, 0.004).translate((mx + md / 2 - 0.004, 0, 0.73))
    neck = _rr(0.05, 0.08, 0.015).extrude(1.065 - (mt - 0.002)).translate((mx, 0, mt - 0.002))

    # Head (authored in head frame, origin at head centre, x forward) with an RGB-D face.
    head = rounded_box(0.115, 0.180, 0.080, 0.022).translate((0.003, 0, 0))
    face = rounded_box(0.012, 0.150, 0.036, 0.006).translate((0.058, 0, 0))
    lenses = Manifold()
    for y, r in ((-0.048, 0.0085), (0.0, 0.0065), (0.035, 0.0085)):
        lenses = lenses + Manifold.cylinder(0.006, r, r, 32).rotate((0, 90, 0)).translate((0.0615, y, 0))
    ir = Manifold.cylinder(0.004, 0.004, 0.004, 24).rotate((0, 90, 0)).translate((0.0615, 0.062, 0))

    # Wheel (authored in wheel frame: axle along y, origin at hub centre).
    ww = d["wheel_width"]
    tire_profile = [(wr - 0.02, -ww / 2), (wr - 0.007, -ww / 2)] + arc(wr - 0.007, -ww / 2 + 0.007, 0.007,
                                                                       -math.pi / 2, 0, 8) \
        + arc(wr - 0.007, ww / 2 - 0.007, 0.007, 0, math.pi / 2, 8) + [(wr - 0.02, ww / 2)]
    tire = lathe(tire_profile).rotate((90, 0, 0))
    hub = Manifold.cylinder(ww - 0.006, wr - 0.019, wr - 0.019, SEG, True).rotate((90, 0, 0))
    holes = Manifold()
    for k in range(5):
        a = 2 * math.pi * k / 5
        holes = holes + Manifold.cylinder(ww, 0.008, 0.008, 24, True).rotate((90, 0, 0)).translate(
            (0.027 * math.cos(a), 0, 0.027 * math.sin(a)))
    hub = hub - holes
    cap = Manifold.cylinder(ww - 0.002, 0.012, 0.012, 32, True).rotate((90, 0, 0))

    def to_link(m: Manifold, origin) -> Manifold:
        return m.translate(tuple(-v for v in origin))

    base_o = (0, 0, az)
    mast_o = (mx, 0, s1)  # mast_link origin: top of the shell on the mast axis
    lidar_o = (lx, 0, lz)
    parts = {
        "base": [("graphite", to_link(skirt, base_o)), ("accent", to_link(bumper, base_o)),
                 ("shell", to_link(shell, base_o)), ("light", to_link(strip, base_o)),
                 ("graphite", to_link(deck, base_o))],
        "caster": [("graphite", casters[0][2].translate((-casters[0][0], 0, -cr))),
                   ("tire", casters[0][1].translate((-casters[0][0], 0, -cr)))],
        "lidar": [("graphite", to_link(l_base + l_cap, lidar_o)), ("glass", to_link(l_window, lidar_o))],
        "mast": [("shell", to_link(col, mast_o)), ("graphite", to_link(boot + neck, mast_o)),
                 ("accent", to_link(band, mast_o)), ("glass", to_link(screen, mast_o))],
        "head": [("shell", head), ("glass", face), ("lens", lenses), ("metal", ir)],
        "wheel": [("tire", tire), ("hub", hub), ("accent", cap)],
    }
    return parts


# ---------------------------------------------------------------- export
def to_trimesh(m: Manifold):
    import trimesh

    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    f = np.asarray(mesh.tri_verts)
    tm = trimesh.Trimesh(v, f, process=True)
    return trimesh.graph.smooth_shade(tm, angle=math.radians(35))


def write_dae(path: Path, parts: list[tuple[str, Manifold]]) -> None:
    import collada
    from collada import geometry, material, scene, source

    doc = collada.Collada()
    doc.assetInfo.upaxis = collada.asset.UP_AXIS.Z_UP
    doc.assetInfo.unitmeter = 1.0
    doc.assetInfo.unitname = "meter"
    import datetime
    stamp = datetime.datetime(2026, 1, 1)  # fixed, so rebuilding gives byte-identical files
    doc.assetInfo.created = doc.assetInfo.modified = stamp
    nodes, used = [], {}
    for i, (cname, man) in enumerate(parts):
        if cname not in used:
            rgb, spec, shin = COLORS[cname]
            eff = material.Effect(f"{cname}-effect", [], "phong", diffuse=(*rgb, 1.0),
                                  ambient=tuple(c * 0.6 for c in rgb) + (1.0,),
                                  specular=(spec, spec, spec, 1.0), shininess=float(shin))
            mat = material.Material(f"{cname}-material", cname, eff)
            doc.effects.append(eff)
            doc.materials.append(mat)
            used[cname] = mat
        tm = to_trimesh(man)
        vs = source.FloatSource(f"p{i}-pos", np.round(tm.vertices, 6).astype(np.float32).ravel(), ("X", "Y", "Z"))
        ns = source.FloatSource(f"p{i}-nrm", np.round(tm.vertex_normals, 5).astype(np.float32).ravel(),
                                ("X", "Y", "Z"))
        geom = geometry.Geometry(doc, f"part{i}", f"{path.stem}_{i}_{cname}", [vs, ns])
        il = source.InputList()
        il.addInput(0, "VERTEX", f"#p{i}-pos")
        il.addInput(1, "NORMAL", f"#p{i}-nrm")
        idx = np.stack([tm.faces, tm.faces], axis=-1).ravel()
        geom.primitives.append(geom.createTriangleSet(idx, il, f"m{i}"))
        doc.geometries.append(geom)
        nodes.append(scene.Node(f"node{i}", children=[
            scene.GeometryNode(geom, [scene.MaterialNode(f"m{i}", used[cname], inputs=[])])]))
    sc = scene.Scene("scene", nodes)
    doc.scenes.append(sc)
    doc.scene = sc
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.write(str(path))
    # Gazebo's COLLADA loader can read <transparency>1</transparency> as "fully transparent" and draw
    # nothing; these meshes are opaque, so drop the transparency/reflection tags (opaque by default).
    text = path.read_text()
    text = re.sub(r"\s*<(transparent|transparency|reflective|reflectivity)>.*?</\1>", "", text, flags=re.S)
    text = re.sub(r"\s*<extra>\s*<technique profile=\"GOOGLEEARTH\">.*?</extra>", "", text, flags=re.S)
    path.write_text(text)


# ---------------------------------------------------------------- preview (pyrender, offscreen)
def placements() -> dict:
    """4x4 poses (ground frame) of each mesh, as the URDF places them."""
    d = DIMS
    az = d["axle_z"]

    def T(x=0.0, y=0.0, z=0.0, pitch=0.0):
        c, s = math.cos(pitch), math.sin(pitch)
        return np.array([[c, 0, s, x], [0, 1, 0, y], [-s, 0, c, z], [0, 0, 0, 1]])

    return {
        "base": [T(z=az)],
        "caster": [T(x, 0, d["caster_radius"]) for x in (d["caster_x"], -d["caster_x"])],
        "lidar": [T(d["lidar_x"], 0, d["lidar_scan_z"])],
        "mast": [T(d["mast_x"], 0, d["shell_z"][1])],
        "head": [T(d["mast_x"], 0, d["head_z"], d["head_pitch"])],
        "wheel": [T(0, s * d["wheel_y"], az) for s in (1, -1)],
    }


def preview(parts, png: Path) -> None:
    """Studio render of the assembled robot (needs pyrender + an EGL/OSMesa GL)."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    from PIL import Image

    # Lighting is baked into vertex colours (key + fill + rim, Lambert + Blinn specular) and rendered
    # with ambient light only: identical results on every GL driver, including headless EGL.
    scene = pyrender.Scene(bg_color=[1, 1, 1, 0], ambient_light=[1.0, 1.0, 1.0])
    lights = [(np.array([0.5, -0.7, 0.8]), 0.75), (np.array([-0.7, 0.5, 0.3]), 0.25), (np.array([-0.4, -0.8, 0.1]), 0.2)]
    view = np.array([0.6, -0.7, 0.35])
    poses = placements()
    for name, plist in parts.items():
        for cname, man in plist:
            rgb, spec, shin = COLORS[cname]
            tm = to_trimesh(man)
            for pose in poses[name]:
                t = tm.copy()
                t.apply_transform(pose)
                n = t.vertex_normals
                c = np.full((len(n), 3), 0.22) * rgb
                for d_, k in lights:
                    d_ = d_ / np.linalg.norm(d_)
                    lam = np.clip(n @ d_, 0, 1)[:, None]
                    h = (d_ + view / np.linalg.norm(view))
                    h /= np.linalg.norm(h)
                    sp = np.clip(n @ h, 0, 1)[:, None] ** max(shin, 1)
                    c = c + k * lam * np.asarray(rgb) + k * spec * 0.6 * sp
                t.visual.vertex_colors = np.c_[np.clip(c, 0, 1) * 255, np.full(len(n), 255)].astype(np.uint8)
                scene.add(pyrender.Mesh.from_trimesh(t, smooth=True))

    def look_at(eye, target, up=(0, 0, 1)):
        eye, target, up = map(np.asarray, (eye, target, up))
        f = target - eye
        f = f / np.linalg.norm(f)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
        return m

    cam = pyrender.PerspectiveCamera(yfov=math.radians(28))
    views = []
    renderer = pyrender.OffscreenRenderer(560, 900)
    for eye in ((2.2, -1.8, 1.25), (-2.0, -1.9, 1.15)):
        node = scene.add(cam, pose=look_at(eye, (0, 0, 0.56)))
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.FLAT)
        img = Image.fromarray(color, "RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        views.append(Image.alpha_composite(bg, img).convert("RGB"))
        scene.remove_node(node)
    renderer.delete()
    sheet = Image.new("RGB", (sum(v.width for v in views), views[0].height), "white")
    x = 0
    for v in views:
        sheet.paste(v, (x, 0))
        x += v.width
    png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(png, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    parts = build()
    for name, plist in parts.items():
        for _, m in plist:
            assert m.status().name == "NoError" and not m.is_empty(), name
        write_dae(OUT / f"{name}.dae", plist)
        print(f"wrote {(OUT / f'{name}.dae').relative_to(ROOT)}")
    if args.preview:
        png = ROOT / "docs" / "media" / "robot_preview.png"
        preview(parts, png)
        print(f"wrote {png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
