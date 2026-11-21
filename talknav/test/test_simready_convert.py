"""USD -> Gazebo conversion on synthetic stages (no network): units, up axis, transforms,
GeomSubset materials, UsdPreviewSurface textures, Omniverse MDL colours, usdz packages,
fitting modes and the written model files."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "simready"))
import usd_to_gazebo as u2g  # noqa: E402


def _box(stage, path, sx, sy, sz):
    """Axis-aligned box mesh centred on x/y, from 0 to sz in the stage's up axis... built in local coords."""
    m = UsdGeom.Mesh.Define(stage, path)
    x, y, z = sx / 2, sy / 2, sz
    pts = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
    return m


def _preview_material(stage, path, tex_path=None, rgb=(0.2, 0.3, 0.4)):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    if tex_path:
        tx = UsdShade.Shader.Define(stage, f"{path}/Tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _mdl_material(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


@pytest.fixture
def texture(tmp_path):
    p = tmp_path / "tex.png"
    Image.new("RGB", (8, 8), (200, 40, 30)).save(p)
    return p


def make_yup_cm(tmp_path, texture) -> Path:
    """1.0 x 0.5 x 0.3 m box authored in centimetres, Y-up, with a textured preview surface."""
    path = tmp_path / "yup.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    # in Y-up, height is along Y: author x=100, y(height)=30, z(depth)=50 via a rotated box
    m = UsdGeom.Mesh.Define(stage, "/Asset/Body")
    pts = []
    for (x, y, z) in [(-50, 0, -25), (50, 0, -25), (50, 0, 25), (-50, 0, 25),
                      (-50, 30, -25), (50, 30, -25), (50, 30, 25), (-50, 30, 25)]:
        pts.append(Gf.Vec3f(x, y, z))
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                         UsdGeom.Tokens.faceVarying).Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
    mat = _preview_material(stage, "/Asset/Looks/Tex", texture.name)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return path


def test_units_up_axis_and_texture(tmp_path, texture):
    parts = u2g.load_usd(make_yup_cm(tmp_path, texture))
    lo, hi = u2g.bounds(parts)
    np.testing.assert_allclose(hi - lo, [1.0, 0.5, 0.3], atol=1e-6)
    assert lo[2] == pytest.approx(0.0)
    assert parts[0].texture is not None and parts[0].uv is not None
    assert parts[0].texture.getpixel((0, 0))[:3] == (200, 40, 30)
    # outward normals: the top face's normals point up in Z-up
    p = parts[0]
    top_tris = np.all(p.vertices[p.faces][:, :, 2] > 0.29, axis=1)
    assert top_tris.sum() == 2
    np.testing.assert_allclose(p.normals[p.faces[top_tris].ravel()], [[0, 0, 1]] * 6, atol=1e-6)


def test_transforms_subsets_and_mdl(tmp_path):
    path = tmp_path / "zup.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, "/Asset")
    xf.AddTranslateOp().Set(Gf.Vec3d(5, 5, 1))
    xf.AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
    m = _box(stage, "/Asset/Box", 0.5, 0.25, 0.1)
    green = _mdl_material(stage, "/Asset/Looks/Green", (0, 1, 0))
    blue = _preview_material(stage, "/Asset/Looks/Blue", rgb=(0, 0, 1))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(green)
    sub = UsdGeom.Subset.CreateGeomSubset(m, "top", UsdGeom.Tokens.face, [1], "materialBind")
    UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(blue)
    stage.GetRootLayer().Save()

    parts = u2g.load_usd(path)
    lo, hi = u2g.bounds(parts)
    np.testing.assert_allclose(hi - lo, [1.0, 0.5, 0.2], atol=1e-6)
    np.testing.assert_allclose(lo, [4.5, 4.75, 1.0], atol=1e-6)
    colors = sorted(p.color[:3] for p in parts)
    assert (0.0, 0.0, 1.0) in colors and (0.0, 1.0, 0.0) in colors
    assert sum(len(p.faces) for p in parts) == 12


def test_usdz_package_textures(tmp_path, texture):
    src = make_yup_cm(tmp_path, texture)
    pkg = tmp_path / "pkg.usdz"
    with zipfile.ZipFile(pkg, "w", zipfile.ZIP_STORED) as z:  # usdz = uncompressed zip
        z.write(src, "yup.usda")
        z.write(texture, "tex.png")
    parts = u2g.load_usd(pkg)
    assert parts[0].texture is not None


def test_fit_modes(tmp_path, texture):
    parts = u2g.load_usd(make_yup_cm(tmp_path, texture))  # 1.0 x 0.5 x 0.3
    fitted, info = u2g.fit(parts, (0.5, 0.5, 0.5), "fit")
    np.testing.assert_allclose(info["size"], [0.5, 0.25, 0.15], atol=1e-6)
    lo, hi = u2g.bounds(fitted)
    assert lo[2] == pytest.approx(0) and (lo[0] + hi[0]) == pytest.approx(0)
    # long axis is rotated to match the target's long axis
    rot, info = u2g.fit(parts, (0.5, 1.0, 0.3), "fit")
    np.testing.assert_allclose(info["size"], [0.5, 1.0, 0.3], atol=1e-6)
    tiled, info = u2g.fit(parts, (3.2, 0.5, 0.3), "tile")
    assert info["tiles"] == 3
    np.testing.assert_allclose(info["size"], [3.0, 0.5, 0.3], atol=1e-6)
    st, info = u2g.fit(parts, (2.0, 1.0, 0.9), "stretch")
    np.testing.assert_allclose(info["size"], [2.0, 1.0, 0.9], atol=1e-6)
    # normals stay unit length after a non-uniform stretch
    n = np.concatenate([p.normals for p in st])
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)


def test_tint_and_model_files(tmp_path, texture):
    parts = u2g.load_usd(make_yup_cm(tmp_path, texture))
    parts, _ = u2g.fit(parts, (0.45, 0.45, 0.45))
    red = u2g.tint(parts, (0.85, 0.12, 0.12))
    px = red[0].texture.getpixel((0, 0))
    assert px[0] > 2 * px[1] and px[0] > 2 * px[2]
    out = tmp_path / "sr_red_box"
    u2g.write_model(red, out, "sr_red_box", source="nvidia/simready-assets/x", license="CC-BY-4.0",
                    attribution="test")
    obj = (out / "meshes" / "visual.obj").read_text()
    assert "mtllib visual.mtl" in obj and "vn " in obj and "vt " in obj
    assert "map_Kd" in (out / "meshes" / "visual.mtl").read_text()
    sdf = (out / "model.sdf").read_text()
    assert "model://sr_red_box/meshes/visual.obj" in sdf and "<static>true</static>" in sdf
    assert "CC-BY-4.0" in (out / "model.config").read_text()
