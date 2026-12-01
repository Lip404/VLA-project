# scripts/setup

One script per stage. Run them top to bottom on a fresh rented GPU instance.

| file | stage | what it does |
| --- | --- | --- |
| `install_env.sh` | 1 | install system libs, pin pip to PyPI, clone robosuite/robocasa/GR00T, install the pinned package set. Use this only on a **fresh** box. |
| `download_hf_data.py` | 2 | pull the 5 asset zips, the 86 lightwheel category zips and the GR00T checkpoint from the HF mirror over IPv4, resuming and retrying until nothing is missing. |
| `extract_assets.py` | 3 | unzip the 5 big zips + 86 category zips. No skip guard on purpose. |
| `arrange_assets.py` | 4 | move categories into `assets/fixtures/<cat>` and `assets/objects/lightwheel/<cat>` where robocasa looks for them. |
| `patch_eagle25_sdpa.py` | 1b | rewrite the vendored Eagle2.5 backbone to use SDPA instead of flash-attn. Called by `install_env.sh`; re-run after **re-cloning** `gr00t_robocasa`. |

## Restoring an existing environment instead

If the netdisk backup is available, skip `install_env.sh` and do:

```bash
cp /mnt/backup_20261130/venv_robocasa.tar.gz /root/ && cd /root && tar xzf venv_robocasa.tar.gz
source /root/venv_robocasa/bin/activate
git clone -b feat-sim-system1-integration https://github.com/Lip404/VLA-project.git
git clone https://github.com/robocasa/robocasa.git
git clone https://github.com/robocasa-benchmark/Isaac-GR00T.git gr00t_robocasa
git clone https://github.com/ARISE-Initiative/robosuite.git
cd /root/robosuite && pip install -e . --no-deps --config-settings editable_mode=compat
cd /root/robocasa && pip install -e . --no-deps --config-settings editable_mode=compat
cd /root/gr00t_robocasa && pip install -e . --no-deps
python scripts/setup/patch_eagle25_sdpa.py
python scripts/setup/download_hf_data.py   # skips the files already copied below
```

Then copy the zips and weights from `/mnt`, run `extract_assets.py` and
`arrange_assets.py`. Note `--no-deps` is mandatory here: without it robocasa's
editable install re-resolves its loose pins and downgrades the packages gr00t
needs.

## Setting expectations

- assets on disk: ~35 GB after extraction, 9.9 GB compressed stays in `_downloads/`
- checkpoint: 7.1 GB, 8 files
- one episode: 2–2.5 min when it succeeds, 5–6 min when it burns the 750-step budget
- baseline reference: 0.80 (4/5) on `PickPlaceCounterToCabinet`
- the whole rebuild takes ~1 h from scratch, ~30 min from the netdisk backup
