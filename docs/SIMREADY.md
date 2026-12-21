# Realistic world with NVIDIA SimReady assets

The default world draws objects and furniture as primitives, so it builds anywhere and CI can check it.
`tools/simready/fetch_simready.py` swaps them for [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets)
OpenUSD assets (CC BY 4.0): it downloads only the asset folders the layout needs, converts USD to
textured OBJ models, scales each one into its box from `layout/building.yaml` and recolours the ones
whose colour the agent talks about ("the red box"). The map, the keepout mask, the agent's world model and
the benchmark do not change.

```bash
pip install --user --break-system-packages "huggingface_hub>=0.24" usd-core pillow numpy pyyaml
cd ~/talknav_ws/src/talknav
python3 tools/simready/fetch_simready.py --search "office chair"   # browse the catalog
python3 tools/simready/fetch_simready.py                           # ~1-3 GB download, cached in ~/.cache/talknav
cd ~/talknav_ws && colcon build --symlink-install --packages-select talknav_gazebo
ros2 launch talknav_bringup talknav.launch.py world:=simready
```

Asset choices are matched by keywords in `layout/simready.yaml`. The script prints the alternatives it found for
each category; pin one with `asset: <folder>` and rerun. `layout/simready.lock.yaml` records the chosen
folders and the dataset commit, so the world is reproducible. Converted models are git-ignored, and
`talknav_gazebo/models/ATTRIBUTION.md` lists their sources and licenses.
