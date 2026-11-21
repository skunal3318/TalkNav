"""fetch_simready end to end with a fake Hugging Face API: catalog ranking, USD entry-file choice,
conversion of every placed instance, world with <include>s, lock file and attribution."""
from __future__ import annotations

import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("pxr")
pytest.importorskip("PIL")
from pxr import Gf, Usd, UsdGeom  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "simready"))
import fetch_simready as fs  # noqa: E402

FOLDERS = ["food_produce_banana_m01", "cardboard_box_a01", "cardboard_box_lid_a02", "office_chair_m01",
           "chair_stool_a01", "toolbox_metal_red_a01", "refrigerator_m01", "office_desk_a01",
           "kitchen_cabinet_base_a01", "shelf_metal_a03", "conference_table_a01", "server_rack_a01"]


def test_rank_uses_groups_avoid_and_prefer():
    spec = {"search": [["cardboard", "box"], ["box"]], "avoid": ["lid"]}
    assert fs.rank(FOLDERS, spec)[0] == "cardboard_box_a01"
    assert fs.rank(FOLDERS, {"search": [["office", "chair"], ["chair"]], "avoid": ["stool"]}) == ["office_chair_m01"]
    assert fs.rank(FOLDERS, {"search": [["person"]]}) == []
    assert fs.matches(fs.tokens("Shelves_Metal"), "shelf") is False  # plural forms need their own token
    assert fs.matches(fs.tokens("toolboxes_set"), "toolbox")


def _cube_usd(path: Path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    m = UsdGeom.Mesh.Define(stage, "/A/M")
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    stage.GetRootLayer().Save()


def test_main_usd_prefers_shallow_named_entry(tmp_path):
    f = tmp_path / "office_chair_m01"
    (f / "payloads").mkdir(parents=True)
    _cube_usd(f / "payloads" / "geo.usd")
    _cube_usd(f / "office_chair_m01_physics.usd")
    _cube_usd(f / "office_chair_m01.usd")
    assert fs.main_usd(f).name == "office_chair_m01.usd"


def test_end_to_end_with_fake_hub(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    models = tmp_path / "models"
    world = tmp_path / "building_simready.sdf"
    lock = tmp_path / "simready.lock.yaml"
    monkeypatch.setattr(fs, "CACHE", cache)
    monkeypatch.setattr(fs, "MODELS", models)
    monkeypatch.setattr(fs, "WORLD", world)
    monkeypatch.setattr(fs, "LOCK", lock)

    class Entry:
        def __init__(self, p):
            self.path = p

    class FakeApi:
        def list_repo_tree(self, *a, **k):
            return [Entry(f) for f in FOLDERS] + [Entry("README.md")]

        def dataset_info(self, *a, **k):
            return types.SimpleNamespace(sha="0123456789abcdef")

    def fake_snapshot(repo, repo_type, revision, allow_patterns, local_dir):
        folder = allow_patterns[0].split("/")[0]
        d = Path(local_dir) / folder
        d.mkdir(parents=True, exist_ok=True)
        _cube_usd(d / f"{folder}.usd")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = FakeApi
    hub.snapshot_download = fake_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(sys, "argv", ["fetch_simready.py"])

    assert fs.main() == 0
    root = ET.parse(world).getroot()
    includes = {i.find("name").text: i.find("uri").text for i in root.iter("include")}
    assert includes["toolbox"] == "model://sr_toolbox"
    assert includes["chair_left"] == "model://sr_chair_left"
    assert includes["visitor"].startswith("https://fuel.gazebosim.org/")  # no person in the fake catalog
    assert "server_rack_a" in includes and "shelf_3" in includes
    # categories with no catalog match keep their primitive model in the world
    names = {m.get("name") for m in root.iter("model")}
    assert "laptop" in names and "laptop" not in includes
    assert (models / "sr_toolbox" / "meshes" / "visual.obj").exists()
    assert "0123456789abcdef" in lock.read_text() and "toolbox_metal_red_a01" in lock.read_text()
    assert "CC-BY-4.0" in (models / "ATTRIBUTION.md").read_text()
    # the lock is reused: a second run resolves nothing new and still succeeds
    assert fs.main() == 0


def test_shared_dependencies_are_downloaded(tmp_path, monkeypatch):
    """An asset whose material points at a texture in another folder of the dataset."""
    from PIL import Image
    from pxr import Sdf, UsdShade

    cache = tmp_path / "cache"
    monkeypatch.setattr(fs, "CACHE", cache)
    cfg = {"dataset": "nvidia/simready-assets"}
    root = cache / "nvidia__simready-assets"
    usd = root / "office_chair_m01" / "office_chair_m01.usda"
    usd.parent.mkdir(parents=True)
    _cube_usd(usd)
    stage = Usd.Stage.Open(str(usd))
    mat = UsdShade.Material.Define(stage, "/A/Looks/M")
    sh = UsdShade.Shader.Define(stage, "/A/Looks/M/Tex")
    sh.CreateIdAttr("UsdUVTexture")
    sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("../shared_textures/fabric.png")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/A/M")).Bind(mat)
    stage.GetRootLayer().Save()
    asked = []

    def fake_snapshot(repo, repo_type, revision, allow_patterns, local_dir):
        asked.extend(allow_patterns)
        for pat in allow_patterns:
            f = Path(local_dir) / pat
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4), (10, 20, 30)).save(f)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = fake_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert fs.fetch_dependencies(cfg, usd, "rev") == 1
    assert asked == ["shared_textures/fabric.png"]
    assert (root / "shared_textures" / "fabric.png").exists()
