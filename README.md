# Space Sim

Explore the Solar System in a real-time, interactive 3D orbital simulation. Space Sim loads physical and orbital data from YAML, computes the motion of celestial bodies, and renders them with OpenGL.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-informational)

## What it does

- Simulates up to 200 bodies using pairwise gravity and RK4 integration.
- Starts from the bundled J2000 Solar System dataset: the Sun, eight planets, and 21 moons.
- Draws orbital paths, body labels, and a heads-up display for simulation time and controls.
- Lets you track bodies, adjust time warp, pause, step forward, and jump to a date.
- Supports custom YAML systems, optional body textures, and color overrides.

## Quick start

Python 3.12 and a working desktop OpenGL environment are required to run from source.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r dependancies.txt
.venv/bin/python main.py
```

Without an explicit configuration, the graphical app asks which system to launch
from `orbital-data-yaml/`. Choose a specific configuration with `--config` (or `-c`):

```sh
.venv/bin/python main.py --config /path/to/your-system.yaml
```

Without `--config`, the graphical application opens a menu listing YAML files
in `orbital-data-yaml/`. The folder also contains an example TRAPPIST-1 system.

## Build

### Linux

Install the system packages `binutils` and `libglu1-mesa`, then create the virtual environment and install the Python requirements as shown above. Build a standalone executable with:

```sh
./build_linux.sh
```

The output is `dist/orbital-sim`.

### Windows

Create a Python 3.12 virtual environment and install the requirements:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r dependancies.txt
.\build_windows.ps1
```

The output is `dist\orbital-sim.exe`. The packaged app includes all YAML files in
`orbital-data-yaml/` and asks which system to launch.

## Controls

| Input | Action |
| --- | --- |
| `T` | Cycle the tracked body |
| `0`–`9` | Track a body by its list position |
| `+` / `-` or `]` / `[` | Increase / decrease time warp |
| `P` | Pause or resume |
| `.` | Advance one step while paused |
| `F` | Enter a destination date |
| `F11` | Toggle fullscreen |
| Mouse drag | Orbit the camera |
| Mouse wheel or `W` / `S` | Zoom (minimum 100 km from a tracked body's surface) |
| `A` / `D` | Rotate |
| `Q` / `Esc` | Quit |

Date jumps accept `YYYY-MM-DD`, a Julian day, or a whole signed year. The default speed is one simulated day per real second.

## Configuration

The bundled `solar_system_orbital_parameters.yaml` is the default system definition. A body can optionally specify a texture path relative to the YAML file and a color fallback:

```yaml
sun:
  name: Sun
  texture: textures/sun.jpg
  color: "#FFD34E"
```

Colors also accept three RGB channels, either normalized (`[1.0, 0.8, 0.2]`) or in the 0–255 range. When a texture is unavailable, the configured color is used; otherwise the simulation uses a color based on the body's type.

A binary system can be represented with `binary: true` and a
`binary_components`/`components` pair. Each component uses the standard
`physical_parameters` and `orbital_parameters` fields. The pair's
`orbital_parameters` define the relative separation and orientation.

## Releases

Find packaged builds and their matching default configuration in [GitHub Releases](https://github.com/spinnyamy/space-sim/releases). Release notes and asset details are kept in [`releases/`](releases/).
