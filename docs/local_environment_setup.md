# Local environments (training and simulator)

For the Colab rebuild see `docs/ENVIRONMENT_REPRODUCTION.md` and `scripts/setup/`.

## 1. VLA training environment (`vla_env`)

```bash
# Create conda environment
conda create -n vla_env python=3.10
conda activate vla_env
# Install dependencies
pip install torch torchvision pillow
pip install transformers datasets peft accelerate
pip install tqdm sentence-transformers scikit-learn numpy
```

## 2. RoboCasa simulation environment (`robocasa_env`)

The simulator is installed in a separate conda environment from the training one.

```bash
conda create -n robocasa_env python=3.10
conda activate robocasa_env

# IMPORTANT: always use `python -m pip`, never bare `pip`.
# On this machine bare `pip` resolves to the system Python 3.14 and silently installs
# packages into the wrong site-packages, which makes robosuite appear as a
# namespace package (robosuite.__file__ == None) and breaks env initialization.
python -m pip install -e ./robosuite --no-deps --config-settings editable_mode=compat
python -m pip install -e ./robocasa --no-deps --config-settings editable_mode=compat

# Download ~10 GB of kitchen assets (textures / fixtures / objects)
python ./robocasa/robocasa/scripts/download_kitchen_assets.py
```

Verification — both paths must point to the **inner** package directory and must never be `None`:

```bash
python -c "import robosuite, robocasa; print(robosuite.__file__); print(robocasa.__file__)"
```

Expected output:

```
.../VLA-project/robosuite/robosuite/__init__.py
.../VLA-project/robocasa/robocasa/__init__.py
```

After this check passes, run the environment smoke test in the next section.

## Install the project package

From the repository root, in whichever env runs the scripts:

```bash
python -m pip install -e . --no-deps
```

`--no-deps` is deliberate: the pinned simulator / GR00T stack must not be touched. Without the install, run scripts with `PYTHONPATH=.`.
