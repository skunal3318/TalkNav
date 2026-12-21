"""Convert an OpenUSD asset (NVIDIA SimReady) into a static Gazebo model.

Pure functions, no network. Used by tools/simready/fetch_simready.py and tested by
talknav/test/test_simready_convert.py with synthetic USD stages.

    from usd_to_gazebo import load_usd, fit, write_model
    parts = load_usd("asset.usd")             # metres, Z-up, world transforms applied
    parts, info = fit(parts, target=(0.5, 0.5, 0.9), mode="fit")
    write_model(parts, "models/sr_toolbox", name="sr_toolbox", license="CC-BY-4.0", ...)

Handles: upAxis Y/Z, metersPerUnit, xform stacks and instancing, GeomSubset materials,
UsdPreviewSurface (constant or texture diffuse) and Omniverse MDL shaders (OmniPBR / OmniSurface
diffuse inputs), textures inside .usdz packages. Unknown shading falls back to displayColor or grey.
Visual meshes are written as OBJ + MTL + PNG (the most reliable textured format in Gazebo Harmonic
and RViz); collisions are boxes.
"""
from __future__ import annotations

import io
import math
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_TEX = 512  # textures are downscaled to this edge length
MAX_FACES = 40_000  # per asset, after which meshes are decimated (if fast_simplification exists)


@dataclass
class Part:
    vertices: np.ndarray  # (n, 3) float64, metres, Z-up
    faces: np.ndarray  # (m, 3) int
    uv: np.ndarray | None = None  # (n, 2)
    normals: np.ndarray | None = None  # (n, 3) unit vectors
    color: tuple = (0.6, 0.6, 0.6, 1.0)  # base colour (linear 0..1)
    texture: object | None = None  # PIL.Image
    name: str = "part"
    extra: dict = field(default_factory=dict)


# ============================================================================ USD loading
def _read_asset_bytes(resolved: str) -> bytes | None:
    """Read a texture path; supports 'pkg.usdz[inner/tex.png]' package paths."""
    m = re.match(r"^(.*\.usdz)\[(.*)\]$", resolved)
    if m:
        try:
            with zipfile.ZipFile(m.group(1)) as z:
                return z.read(m.group(2))
        except (KeyError, OSError, zipfile.BadZipFile):
            return None
    if resolved and os.path.isfile(resolved):
        return Path(resolved).read_bytes()
    return None


def _load_image(path_attr_value, anchor_dir: Path):
    from PIL import Image

    if path_attr_value is None:
        return None
    resolved = getattr(path_attr_value, "resolvedPath", "") or ""
    raw = getattr(path_attr_value, "path", "") or ""
    data = _read_asset_bytes(resolved)
    if data is None and raw:
        cand = anchor_dir / raw.lstrip("./")
        data = cand.read_bytes() if cand.is_file() else None
    if data is None:
        return None
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:  # noqa: BLE001 - EXR/DDS or broken files: fall back to a colour
        return None
    img = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
    if max(img.size) > MAX_TEX:
        img.thumbnail((MAX_TEX, MAX_TEX))
    return img


def _input_value(shader, names):
    """Value of the first existing input, following one connection hop."""
    for n in names:
        inp = shader.GetInput(n)
        if not inp:
            continue
        if inp.HasConnectedSource():
            src = inp.GetConnectedSource()
            return ("connected", src[0], src[1])
        v = inp.Get()
        if v is not None:
            return ("value", v, None)
    return None


def _material_shaders(material):
    """Surface shaders of a material: the bound surface outputs first, then every shader inside."""
    from pxr import Usd, UsdShade

    found = []
    for ctx in ([], ["mdl"]):
        try:
            src = material.ComputeSurfaceSource(ctx)[0] if ctx else material.ComputeSurfaceSource()[0]
        except Exception:  # noqa: BLE001 - older USD signatures
            src = None
        if src and src.GetPrim().IsValid() and src not in found:
            found.append(src)
    for p in Usd.PrimRange(material.GetPrim()):
        if p.IsA(UsdShade.Shader):
            sh = UsdShade.Shader(p)
            if sh not in found:
                found.append(sh)
    return found


def _material_look(material, anchor_dir: Path):
    """(rgba | None, PIL image | None) for a UsdShade.Material."""
    from pxr import UsdShade

    color, tex = None, None
    if not material:
        return color, tex
    shaders = _material_shaders(material)
    for sh in shaders:
        sid = (sh.GetIdAttr().Get() or "") if sh.GetIdAttr() else ""
        if sid == "UsdPreviewSurface":
            r = _input_value(sh, ["diffuseColor"])
            if r and r[0] == "value":
                color = tuple(float(c) for c in r[1])[:3]
            elif r and r[0] == "connected":
                tsh = UsdShade.Shader(r[1].GetPrim())
                fv = tsh.GetInput("file")
                if fv:
                    tex = _load_image(fv.Get(), anchor_dir)
                fb = tsh.GetInput("fallback")
                if fb and fb.Get() is not None and color is None:
                    color = tuple(float(c) for c in fb.Get())[:3]
            op = _input_value(sh, ["opacity"])
            alpha = float(op[1]) if op and op[0] == "value" else 1.0
            return (*(color or (0.7, 0.7, 0.7)), alpha), tex
    # Omniverse MDL (OmniPBR, OmniSurface, OmniGlass, ...)
    for sh in shaders:
        r = _input_value(sh, ["diffuse_texture", "albedo_texture", "base_color_texture"])
        if r and r[0] == "value":
            tex = _load_image(r[1], anchor_dir)
        c = _input_value(sh, ["diffuse_color_constant", "diffuse_tint", "base_color", "albedo_color"])
        if c and c[0] == "value" and color is None:
            color = tuple(float(x) for x in c[1])[:3]
        if tex is not None or color is not None:
            break
    return ((*color, 1.0) if color else None), tex


def _primvar(mesh_api, name):
    from pxr import UsdGeom

    pv = UsdGeom.PrimvarsAPI(mesh_api.GetPrim()).GetPrimvar(name)
    if not pv or not pv.HasValue():
        return None, None
    vals = pv.ComputeFlattened()
    return (np.asarray(vals) if vals is not None else None), pv.GetInterpolation()


def load_usd(path: str | Path) -> list[Part]:
    """All renderable meshes of a USD file as Parts in metres, Z-up, world space."""
    from pxr import Usd, UsdGeom, UsdShade

    path = Path(path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"cannot open {path}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up = UsdGeom.GetStageUpAxis(stage)
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    anchor = path.parent
    looks: dict = {}
    parts: list[Part] = []
    it = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
    for prim in it:
        img = UsdGeom.Imageable(prim)
        if img and img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            it_prune = getattr(it, "PruneChildren", None)
            if it_prune:
                it_prune()
            continue
        if img and img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idx:
            continue
        pts = np.asarray(pts, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.int64)
        idx = np.asarray(idx, dtype=np.int64)
        m = np.asarray(xc.GetLocalToWorldTransform(prim), dtype=np.float64)  # row-vector convention
        world = np.c_[pts, np.ones(len(pts))] @ m
        world = world[:, :3] * mpu
        if up == UsdGeom.Tokens.y:  # Y-up -> Z-up: rotate +90 deg about X
            world = np.c_[world[:, 0], -world[:, 2], world[:, 1]]
        if np.linalg.det(m[:3, :3]) < 0:  # mirrored transform flips winding
            flip = True
        else:
            flip = False
        if (mesh.GetOrientationAttr().Get() or "rightHanded") == "leftHanded":
            flip = not flip

        # triangulate faces (fan) and keep a map triangle -> source face and face-vertex corners
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        tri_fv, tri_face = [], []
        for f, (s, c) in enumerate(zip(starts, counts)):
            for k in range(1, c - 1):
                tri_fv.append((s, s + k, s + k + 1))
                tri_face.append(f)
        if not tri_fv:
            continue
        tri_fv = np.asarray(tri_fv, dtype=np.int64)
        tri_face = np.asarray(tri_face, dtype=np.int64)
        if flip:
            tri_fv = tri_fv[:, ::-1]

        nrm, n_interp = _primvar(mesh, "normals")
        if nrm is None and mesh.GetNormalsAttr().HasValue():
            nrm, n_interp = np.asarray(mesh.GetNormalsAttr().Get()), mesh.GetNormalsInterpolation()
        if nrm is not None:
            nrm = np.asarray(nrm, dtype=np.float64) @ np.linalg.inv(m[:3, :3])  # inverse-transpose (row vectors)
            if up == UsdGeom.Tokens.y:
                nrm = np.c_[nrm[:, 0], -nrm[:, 2], nrm[:, 1]]
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12

        st, interp = _primvar(mesh, "st")
        if st is None:
            st, interp = _primvar(mesh, "UVMap")

        # material per face: subsets first, then the mesh binding
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        face_mat = [bound] * len(counts)
        for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
            sm = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            if sm:
                for fi in subset.GetIndicesAttr().Get() or []:
                    if 0 <= fi < len(face_mat):
                        face_mat[fi] = sm
        disp, disp_interp = _primvar(mesh, "displayColor")
        disp_rgb = tuple(float(c) for c in disp[0])[:3] if disp is not None and len(disp) else None

        groups: dict = {}
        for t, f in enumerate(tri_face):
            key = face_mat[f].GetPath() if face_mat[f] else None
            groups.setdefault(key, []).append(t)
        for key, tris in groups.items():
            tris = np.asarray(tris)
            fv = tri_fv[tris]  # face-vertex indices (corners)
            verts = world[idx[fv.ravel()]]
            faces = np.arange(len(verts)).reshape(-1, 3)
            normals = None
            if nrm is not None:
                if n_interp == "faceVarying" and len(nrm) == len(idx):
                    normals = nrm[fv.ravel()]
                elif n_interp in ("vertex", "varying") and len(nrm) == len(pts):
                    normals = nrm[idx[fv.ravel()]]
                elif n_interp == "uniform" and len(nrm) == len(counts):
                    normals = np.repeat(nrm[tri_face[tris]], 3, axis=0)
            if normals is None:
                normals = _flat_normals(verts, faces)
            uv = None
            if st is not None:
                if interp == "faceVarying" and len(st) == len(idx):
                    uv = st[fv.ravel()]
                elif interp in ("vertex", "varying") and len(st) == len(pts):
                    uv = st[idx[fv.ravel()]]
            mat = face_mat[tri_face[tris[0]]]
            if key not in looks:
                looks[key] = _material_look(mat, anchor) if mat else (None, None)
            rgba, tex = looks[key]
            if rgba is None:
                rgba = (*(disp_rgb or (0.6, 0.6, 0.6)), 1.0)
            parts.append(Part(verts.astype(np.float64), faces, uv if tex is not None else None, normals,
                              tuple(rgba), tex if uv is not None else None, name=prim.GetName()))
    if not parts:
        raise RuntimeError(f"{path.name}: no renderable meshes")
    return parts


def _flat_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return np.repeat(n, 3, axis=0)


# ============================================================================ fitting
def bounds(parts: list[Part]) -> tuple[np.ndarray, np.ndarray]:
    allv = np.concatenate([p.vertices for p in parts])
    return allv.min(axis=0), allv.max(axis=0)


def _transform(parts, R=None, s=1.0, t=(0, 0, 0)):
    """x' = s * R x + t for every part (R may be a non-uniform scale; normals use its inverse-transpose)."""
    from dataclasses import replace

    out = []
    for p in parts:
        v, n = p.vertices, p.normals
        if R is not None:
            R = np.asarray(R, dtype=np.float64)
            v = v @ R.T
            if n is not None:
                n = n @ np.linalg.inv(R)
                n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        out.append(replace(p, vertices=v * s + np.asarray(t, dtype=np.float64), normals=n, extra=dict(p.extra)))
    return out


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def fit(parts: list[Part], target, mode: str = "fit", yaw: float = 0.0, auto_rotate: bool = True):
    """Place the asset in a target box (sx, sy, sz): bottom-centre at the origin.

    mode = 'fit'     uniform scale so the asset fits inside the box (keeps proportions)
           'metric'  keep the real size from USD units (only re-centre)
           'stretch' scale each axis to the box (for plain furniture slabs)
           'tile'    uniform-fit the short axis and height, then repeat along the long axis
    Returns (parts, info) where info has the scale used and the final size.
    """
    tx, ty, tz = (float(v) for v in target)
    parts = _transform(parts, _rz(yaw)) if yaw else parts
    lo, hi = bounds(parts)
    ext = hi - lo
    if auto_rotate and mode in ("fit", "tile", "stretch"):
        # align the asset's long horizontal axis with the box's long horizontal axis
        if (ext[0] - ext[1]) * (tx - ty) < 0 and abs(ext[0] - ext[1]) > 0.05 * max(ext[:2]):
            parts = _transform(parts, _rz(90))
            lo, hi = bounds(parts)
            ext = hi - lo
    ext = np.maximum(ext, 1e-6)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    parts = _transform(parts, t=-centre)
    info = {"metric_size": [round(float(e), 3) for e in ext]}
    if mode == "metric":
        s = 1.0
    elif mode == "stretch":
        S = np.diag([tx / ext[0], ty / ext[1], tz / ext[2]])
        parts = _transform(parts, S)
        s = float((tx / ext[0] * ty / ext[1] * tz / ext[2]) ** (1 / 3))
    elif mode == "tile":
        long_x = tx >= ty
        short_t, short_e = (ty, ext[1]) if long_x else (tx, ext[0])
        s = min(short_t / short_e, tz / ext[2])
        unit = (ext[0] if long_x else ext[1]) * s
        L = tx if long_x else ty
        n = max(1, int(L // unit + 1e-6))
        scaled = _transform(parts, s=s)
        tiled = []
        for k in range(n):
            off = (k - (n - 1) / 2) * unit
            tiled += _transform(scaled, t=(off, 0, 0) if long_x else (0, off, 0))
        parts = tiled
        info["tiles"] = n
    else:
        s = min(tx / ext[0], ty / ext[1], tz / ext[2])
    if mode in ("fit", "metric"):
        parts = _transform(parts, s=s)
    lo, hi = bounds(parts)
    info["scale"] = round(float(s), 4)
    info["size"] = [round(float(v), 3) for v in (hi - lo)]
    return parts, info


# ============================================================================ tinting
def tint(parts: list[Part], rgb) -> list[Part]:
    """Recolour an asset to a semantic colour, keeping its texture detail as shading."""
    from dataclasses import replace

    from PIL import Image, ImageOps

    out = []
    rgb = tuple(float(c) for c in rgb)
    for p in parts:
        if p.texture is not None:
            g = ImageOps.grayscale(p.texture)
            # stretch luminance to 0.45..1 so dark textures still show the colour
            g = g.point(lambda v: int(115 + v * 140 / 255))
            col = Image.merge("RGB", [g.point(lambda v, c=c: int(v * c)) for c in rgb])
            out.append(replace(p, color=(1.0, 1.0, 1.0, p.color[3]), texture=col))
        else:
            lum = 0.3 * p.color[0] + 0.59 * p.color[1] + 0.11 * p.color[2]
            k = 0.55 + 0.45 * lum
            out.append(replace(p, color=(rgb[0] * k, rgb[1] * k, rgb[2] * k, p.color[3])))
    return out


# ============================================================================ writing
def _decimate(parts: list[Part]) -> list[Part]:
    """Keep every asset under MAX_FACES so Gazebo loads it quickly.

    Textured parts are simplified too; their texture is replaced by its average colour, because
    the simplifier does not keep UVs. Small parts are left untouched."""
    total = sum(len(p.faces) for p in parts)
    if total <= MAX_FACES:
        return parts
    try:
        import fast_simplification
    except ImportError:
        print(f"    warning: {total} faces and fast-simplification is not installed; asset may be slow in Gazebo")
        return parts
    keep = 1 - MAX_FACES / total
    out = []
    for p in parts:
        if len(p.faces) < 500:
            out.append(p)
            continue
        color = p.color
        if p.texture is not None:
            avg = np.asarray(p.texture.convert("RGB").resize((1, 1)).getpixel((0, 0)), dtype=float) / 255.0
            color = tuple(float(c) for c in (avg[0] * p.color[0], avg[1] * p.color[1], avg[2] * p.color[2], p.color[3]))
        verts, inv = np.unique(np.round(p.vertices, 5), axis=0, return_inverse=True)
        faces = inv.reshape(-1)[p.faces]
        v, f = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int32), target_reduction=keep)
        if len(f) == 0:
            continue
        v = v.astype(np.float64)[f.ravel()]
        f = np.arange(len(v)).reshape(-1, 3)
        out.append(Part(v, f, None, _flat_normals(v, f), color, None, p.name, p.extra))
    print(f"    simplified {total} -> {sum(len(p.faces) for p in out)} faces")
    return out


def write_obj(parts: list[Part], out_dir: Path, stem: str = "visual") -> list[str]:
    """OBJ + MTL + PNG textures. Returns the written file names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = _decimate(parts)
    mats: dict = {}
    written = [f"{stem}.obj", f"{stem}.mtl"]
    lines = [f"# generated by tools/simready/usd_to_gazebo.py\nmtllib {stem}.mtl\n"]
    mtl = ["# generated by tools/simready/usd_to_gazebo.py\n"]
    vbase = tbase = nbase = 0
    for i, p in enumerate(parts):
        key = (tuple(round(c, 4) for c in p.color), id(p.texture) if p.texture is not None else None)
        if key not in mats:
            mname = f"m{len(mats)}"
            mats[key] = mname
            r, g, b, a = p.color
            mtl.append(f"newmtl {mname}\nKa {r * 0.4:.4f} {g * 0.4:.4f} {b * 0.4:.4f}\nKd {r:.4f} {g:.4f} {b:.4f}\n"
                       f"Ks 0.15 0.15 0.15\nNs 30\nd {a:.3f}\nillum 2\n")
            if p.texture is not None:
                # Gazebo caches textures by file name: prefix the model folder so two models never share one
                tname = f"{out_dir.parent.name}_{stem}_{mname}.png"
                p.texture.save(out_dir / tname, optimize=True)
                written.append(tname)
                mtl.append(f"map_Kd {tname}\n")
        lines.append(f"o {re.sub(r'[^A-Za-z0-9_]', '_', p.name)}_{i}\nusemtl {mats[key]}\n")
        lines.append("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in p.vertices))
        normals = p.normals if p.normals is not None else _flat_normals(p.vertices, p.faces)
        lines.append("".join(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in normals))
        has_uv = p.uv is not None and p.texture is not None
        if has_uv:
            lines.append("".join(f"vt {u:.5f} {v:.5f}\n" for u, v in p.uv))

        def corner(k: int) -> str:
            return f"{k + 1 + vbase}/{k + 1 + tbase}/{k + 1 + nbase}" if has_uv else f"{k + 1 + vbase}//{k + 1 + nbase}"
        lines.append("".join(f"f {corner(a)} {corner(b)} {corner(c)}\n" for a, b, c in p.faces))
        tbase += len(p.uv) if has_uv else 0
        vbase += len(p.vertices)
        nbase += len(normals)
    (out_dir / f"{stem}.obj").write_text("".join(lines))
    (out_dir / f"{stem}.mtl").write_text("".join(mtl))
    return written


def write_model(parts: list[Part], model_dir: str | Path, name: str, *, source: str, license: str,
                attribution: str, collision: str = "box") -> dict:
    """Write a static Gazebo model directory: model.config, model.sdf, meshes/visual.obj."""
    model_dir = Path(model_dir)
    write_obj(parts, model_dir / "meshes")
    lo, hi = bounds(parts)
    size = hi - lo
    centre = (lo + hi) / 2
    (model_dir / "model.config").write_text(f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>NVIDIA (converted by TalkNav tools/simready)</name></author>
  <description>{attribution}
Source: {source}
License: {license}</description>
</model>
""")
    (model_dir / "model.sdf").write_text(f"""<?xml version="1.0"?>
<!-- GENERATED by tools/simready/fetch_simready.py from {source} ({license}). Do not edit. -->
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <pose>{centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f} 0 0 0</pose>
        <geometry><box><size>{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><mesh><uri>model://{name}/meshes/visual.obj</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
""")
    return {"size": [round(float(v), 3) for v in size]}
