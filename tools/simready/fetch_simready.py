#!/usr/bin/env python3
"""Build the realistic TalkNav world from NVIDIA SimReady assets (OpenUSD, Hugging Face).

Downloads ONLY the asset folders the layout needs, converts each USD asset to a static Gazebo
model scaled into its box from layout/building.yaml, and writes
talknav_gazebo/worlds/building_simready.sdf. The primitive world stays the default/CI world.

    pip install --user --break-system-packages "huggingface_hub>=0.24" usd-core pillow numpy pyyaml
    python3 tools/simready/fetch_simready.py --search "office chair"   # browse the catalog
    python3 tools/simready/fetch_simready.py                           # everything
    python3 tools/simready/fetch_simready.py --only chair,toolbox      # some categories
    python3 tools/simready/fetch_simready.py --reresolve               # ignore the lock file
    python3 tools/simready/fetch_simready.py --clean                   # remove converted models + world

Then rebuild (colcon build --packages-select talknav_gazebo) and launch with world:=simready
(the default world:=auto picks it up automatically when it exists).

Outputs (git-ignored except the lock file):
    talknav_gazebo/models/sr_<id>/{model.config, model.sdf, meshes/visual.obj|mtl|png}
    talknav_gazebo/models/ATTRIBUTION.md
    talknav_gazebo/worlds/building_simready.sdf
    layout/simready.lock.yaml            (asset choice per category + dataset commit: commit this)
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_assets as ga  # noqa: E402
import usd_to_gazebo as u2g  # noqa: E402

CONFIG = ROOT / "layout" / "simready.yaml"
LOCK = ROOT / "layout" / "simready.lock.yaml"
MODELS = ROOT / "talknav_gazebo" / "models"
WORLD = ROOT / "talknav_gazebo" / "worlds" / "building_simready.sdf"
CACHE = Path.home() / ".cache" / "talknav" / "simready"
USD_EXT = (".usd", ".usda", ".usdc", ".usdz")


# ---------------------------------------------------------------- catalog
def tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z]+", name.lower()) if t]


def matches(tok: list[str], word: str) -> bool:
    return any(t == word or (len(word) >= 4 and t.startswith(word) and len(t) - len(word) <= 2) for t in tok)


def catalog(api, cfg: dict, refresh: bool = False) -> list[str]:
    """Top-level asset folders of the dataset (cached)."""
    cache = CACHE / cfg["dataset"].replace("/", "__") / "folders.txt"
    if cache.exists() and not refresh:
        return cache.read_text().split()
    print(f"listing {cfg['dataset']} ...", flush=True)
    folders = sorted(e.path for e in api.list_repo_tree(cfg["dataset"], repo_type="dataset",
                                                        revision=cfg.get("revision", "main"), recursive=False)
                     if not Path(e.path).suffix and not e.path.startswith("."))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(folders))
    return folders


def rank(folders: list[str], spec: dict) -> list[str]:
    """Candidates for one entry, best first."""
    avoid = spec.get("avoid", [])
    prefer = spec.get("prefer", [])
    for group in spec.get("search", []):
        hits = []
        for f in folders:
            tok = tokens(f)
            if all(matches(tok, w) for w in group) and not any(matches(tok, a) for a in avoid):
                score = 5 * sum(matches(tok, p) for p in prefer) - 0.1 * len(tok) - 0.01 * len(f)
                hits.append((-score, f))
        if hits:
            return [f for _, f in sorted(hits)]
    return []


# ---------------------------------------------------------------- download
def download(cfg: dict, folder: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    local = CACHE / cfg["dataset"].replace("/", "__")
    snapshot_download(cfg["dataset"], repo_type="dataset", revision=revision,
                      allow_patterns=[f"{folder}/**"], local_dir=str(local))
    return local / folder


DEP_EXT = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".exr", ".hdr"} | set(USD_EXT)


def fetch_dependencies(cfg: dict, usd: Path, revision: str) -> int:
    """Download files the asset references outside its own folder (shared textures, payload layers).

    Returns how many missing files were requested. Library MDL modules (OmniPBR.mdl...) are skipped:
    they ship with Omniverse, and the converter reads their constant/texture inputs directly."""
    from huggingface_hub import snapshot_download
    from pxr import UsdUtils

    local = CACHE / cfg["dataset"].replace("/", "__")
    requested: set[str] = set()
    for _ in range(3):  # a fetched layer may reference more files
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(usd))
        want = set()
        for raw in unresolved:
            raw = str(raw)
            p = Path(raw) if Path(raw).is_absolute() else (usd.parent / raw)
            p = Path(os.path.normpath(p))
            if p.suffix.lower() not in DEP_EXT or not p.is_relative_to(local):
                continue
            rel = p.relative_to(local).as_posix()
            if rel not in requested:
                want.add(rel)
        if not want:
            break
        requested |= want
        snapshot_download(cfg["dataset"], repo_type="dataset", revision=revision, allow_patterns=sorted(want),
                          local_dir=str(local))
    return len(requested)


def main_usd(folder: Path) -> Path:
    files = [p for p in folder.rglob("*") if p.suffix.lower() in USD_EXT]
    if not files:
        raise RuntimeError(f"no USD file in {folder}")
    bad = ("physics", "collision", "collider", "proxy", "material", "mtl", "look", "payload", "_inst")

    def key(p: Path):
        rel = p.relative_to(folder)
        stem = p.stem.lower()
        return (len(rel.parts), any(b in stem for b in bad), folder.name.lower() not in stem, -p.stat().st_size)

    return sorted(files, key=key)[0]


# ---------------------------------------------------------------- main
def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def targets(layout: dict) -> list[dict]:
    """Every object and furniture piece the world needs, with its box and colour."""
    out = []
    for o in layout["objects"]:
        out.append({"name": o["id"], "group": "objects", "kind": o["category"], "size": o["size"],
                    "color": o["color"]})
    for i, (x0, y0, x1, y1, h, kind) in enumerate(layout["furniture"]):
        out.append({"name": ga.furniture_name(i, kind), "group": "furniture", "kind": kind,
                    "size": [round(x1 - x0, 3), round(y1 - y0, 3), h], "color": None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", help="list catalog folders matching these words and exit")
    ap.add_argument("--only", help="comma-separated categories/kinds to (re)build")
    ap.add_argument("--reresolve", action="store_true", help="ignore layout/simready.lock.yaml choices")
    ap.add_argument("--refresh", action="store_true", help="re-list the dataset catalog")
    ap.add_argument("--clean", action="store_true", help="delete converted models and the simready world")
    args = ap.parse_args()

    if args.clean:
        for d in MODELS.glob("sr_*"):
            shutil.rmtree(d)
        WORLD.unlink(missing_ok=True)
        (MODELS / "ATTRIBUTION.md").unlink(missing_ok=True)
        print("removed converted models and building_simready.sdf")
        return 0

    from huggingface_hub import HfApi

    cfg = yaml.safe_load(CONFIG.read_text())
    layout = ga.load()
    api = HfApi()
    folders = catalog(api, cfg, args.refresh)

    if args.search:
        words = tokens(args.search)
        hits = [f for f in folders if all(matches(tokens(f), w) for w in words)]
        print("\n".join(hits) or "no match")
        print(f"\n{len(hits)} of {len(folders)} assets")
        return 0

    lock = yaml.safe_load(LOCK.read_text()) if LOCK.exists() and not args.reresolve else {}
    lock = lock or {}
    revision = lock.get("revision") or api.dataset_info(cfg["dataset"], revision=cfg.get("revision", "main")).sha
    choices: dict = dict(lock.get("assets", {}))
    only = set(args.only.split(",")) if args.only else None

    # 1. resolve one asset per category / furniture kind
    for group in ("objects", "furniture"):
        for kind, spec in cfg[group].items():
            if only and kind not in only and kind in choices:
                continue
            if kind in choices and not args.reresolve and not spec.get("asset"):
                continue
            pick = spec.get("asset") or next(iter(rank(folders, spec)), None)
            choices[kind] = {"asset": pick} if pick else {"fallback": spec.get("fallback")}
            alts = rank(folders, spec)[1:4]
            print(f"{kind:18s} -> {pick or ('(none) fallback ' + str(spec.get('fallback')))}"
                  + (f"    alternatives: {', '.join(alts)}" if alts else ""))

    # 2. download + convert per placed instance
    MODELS.mkdir(parents=True, exist_ok=True)
    loaded: dict = {}
    mapping: dict = {}
    fuel_done: set = set()
    rows = []
    for t in targets(layout):
        spec = cfg[t["group"]].get(t["kind"])
        choice = choices.get(t["kind"]) or {}
        if not spec or not (choice.get("asset") or choice.get("fallback")):
            print(f"  {t['name']}: no asset, keeping the primitive")
            continue
        if not choice.get("asset"):
            url = choice["fallback"]
            if url not in fuel_done:
                fuel_done.add(url)
                # cache it now so the simulation does not need the network at start-up
                if shutil.which("gz"):
                    r = subprocess.run(["gz", "fuel", "download", "-u", url], capture_output=True, text=True)
                    print(f"  fuel: {url} -> {'cached' if r.returncode == 0 else 'download failed: ' + r.stderr.strip()[:120]}")
            mapping[t["name"]] = url
            rows.append((t["name"], url, "see the Gazebo Fuel page"))
            continue
        model = f"sr_{t['name']}"
        mdir = MODELS / model
        if only and t["kind"] not in only and (mdir / "model.sdf").exists():
            mapping[t["name"]] = model
            continue
        folder = choice["asset"]
        try:
            if folder not in loaded:
                usd = main_usd(download(cfg, folder, revision))
                extra = fetch_dependencies(cfg, usd, revision)
                if extra:
                    print(f"  {folder}: fetched {extra} shared file(s) it references")
                loaded[folder] = (u2g.load_usd(usd), usd.relative_to(CACHE / cfg["dataset"].replace("/", "__")))
                choice["usd"] = str(loaded[folder][1])
            parts, usd_rel = loaded[folder]
            fitted, info = u2g.fit(parts, t["size"], spec.get("mode", "fit"), yaw=float(spec.get("yaw", 0)))
            if spec.get("tint") and t["color"]:
                rgb = [float(c) for c in ga.COLOR_RGB[t["color"]].split()]
                fitted = u2g.tint(fitted, rgb)
            if mdir.exists():
                shutil.rmtree(mdir)
            src = f"{cfg['dataset']}@{revision[:10]}/{usd_rel}"
            u2g.write_model(fitted, mdir, model, source=src, license=cfg["license"], attribution=cfg["attribution"])
        except Exception as e:  # noqa: BLE001 - one bad asset must not stop the world build
            print(f"  {t['name']}: FAILED ({e}); keeping the primitive")
            continue
        mapping[t["name"]] = model
        rows.append((t["name"], folder, cfg["license"]))
        note = ""
        if spec.get("mode", "fit") == "fit" and not 0.5 <= info["scale"] <= 2.0:
            note = f"  (real size {info['metric_size']} m, scaled x{info['scale']}: consider another asset)"
        print(f"  {t['name']:16s} {folder}  -> {info['size']}{note}")

    # 3. world + attribution + lock
    WORLD.write_text(ga.make_world(layout, mapping))
    (MODELS / "ATTRIBUTION.md").write_text(
        "# Third-party assets\n\nGenerated by tools/simready/fetch_simready.py; not committed to git.\n\n"
        f"{cfg['attribution']}. Dataset revision `{revision}`. Converted from OpenUSD to OBJ, scaled and,\n"
        "where noted in layout/simready.yaml, recoloured to match the layout.\n\n| model | source asset | license |\n"
        "|---|---|---|\n" + "".join(f"| {a} | {b} | {c} |\n" for a, b, c in rows))
    LOCK.write_text("# GENERATED by tools/simready/fetch_simready.py. Commit this file.\n" + yaml.safe_dump(
        {"dataset": cfg["dataset"], "revision": revision, "assets": choices}, sort_keys=True))
    print(f"\nwrote {_rel(WORLD)} ({len(mapping)} assets), {_rel(LOCK)}")
    print("next: colcon build --packages-select talknav_gazebo && "
          "ros2 launch talknav_bringup talknav.launch.py world:=simready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
