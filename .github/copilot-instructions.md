# Repository Overview

This is a small Python 3.12 desktop/OpenGL orbital simulator. The application is intentionally concentrated in `main.py`: it contains the data model, YAML loading, orbital mechanics, simulation loop, Pygame/OpenGL rendering, input handling, and CLI entry point. There is no package/layout split.

The primary run path is:

1. `main()` parses `--config`/`-c`.
2. `load_yaml()` converts one sun-centered YAML hierarchy into `Body` objects.
3. `Simulation` owns the mutable bodies, elapsed Julian date, speed, pause state, collision state, and recent trajectory samples.
4. `OrbitalRenderer` owns Pygame/OpenGL setup, camera, input, labels, textures, and drawing.
5. `rk4_step()` advances all bodies with pairwise Newtonian gravity in a single coupled integration step.

## Build and Run

Create the environment with the repository's dependencies file (the filename is spelled `dependancies.txt`):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r dependancies.txt
.venv/bin/python main.py --config orbital-data-yaml/solar_system_orbital_parameters.yaml
```

On Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r dependancies.txt
.venv\Scripts\python.exe main.py --config orbital-data-yaml\solar_system_orbital_parameters.yaml
```

Linux build:

```sh
./build_linux.sh
```

Windows build:

```powershell
.\build_windows.ps1
```

Both build scripts use PyInstaller to create `dist/orbital-sim` or `dist\orbital-sim.exe`. The Linux build requires `binutils` and `libglu1-mesa`; the Windows build requires the virtual environment and Python 3.12.

The packaged build and build scripts/spec currently expect `solar_system_orbital_parameters.yaml` at the repository root. The Solar System YAML is currently stored at `orbital-data-yaml/solar_system_orbital_parameters.yaml`; update the packaging `--add-data` entries or restore/copy the file to the expected root location before packaging.

When no `--config` is supplied in a graphical environment, the app opens a YAML selection menu over `orbital-data-yaml/`. `--config` bypasses the menu. Use `--headless-seconds N` or `SPACE_SIM_HEADLESS_SECONDS=N` for console-only runs.

## Validation

No test suite or lint configuration is currently present. Use the smallest available checks:

```sh
.venv/bin/python -m py_compile main.py
xvfb-run -a .venv/bin/python main.py --config orbital-data-yaml/solar_system_orbital_parameters.yaml
```

The headless command is a smoke run; terminate it after startup confirms the expected number of bodies (30 for the bundled Solar System file). There is no existing single-test command because the repository has no test framework or test modules.

## YAML and Physics Conventions

- YAML data is loaded with `yaml.safe_load()` and must use the solar-style hierarchy: a top-level `sun` key, `physical_parameters`, `orbital_parameters`, and nested `planets`/`moons`.
- The loader also accepts alternate center keys such as `kerbol` and any center-body mapping marked `is_center`, because not every system is Solar-centric.
- Kerbol-style nested `color.map_view_body_hex`/`map_view_body_rgb` values are normalized through `parse_color()`.
- Binary pairs can use `binary: true` with `binary_components` or `components`; their relative orbital elements are resolved around the pair's center of mass.
- `load_yaml()` is limited to `MAX_BODIES` (currently 200). Bodies are added depth-first by recursively walking moons.
- The Sun is initialized at the origin; all planets and moons are initialized from Keplerian orbital elements by `orbital_state()`.
- Distances in YAML are kilometers, masses are kilograms, gravitational parameters are `km^3/s^2`, and angles are degrees. Internal positions and velocities are SI: meters and meters/second.
- `G`, `AU`, `DAY`, `YEAR`, and J2000 constants are module-level physics constants. Do not silently mix Julian days, real seconds, and simulated days.
- `Simulation.speed` is in simulated seconds per real second. `Simulation.sim_time` is a Julian day. `advance()` splits long steps to at least `MAX_INTEGRATION_STEP`/96-day steps and at most `MAX_INTEGRATION_SUBSTEPS`.
- Normal speed is capped at 100 simulated years per real second. Date jumps use `warp_target_jd`; they integrate toward the exact target and reset to one simulated day per real second after reaching it.
- Pairwise gravity and RK4 operate on up to 200 bodies. Preserve the 1 km softening value in both `accelerations()` and `rk4_step()` unless softening behavior is intentionally being changed.
- Collision detection treats the sum of physical radii as a collision; it pauses and logs to `logs.txt` once a collision set is found.

## Rendering and Input Conventions

- Textures are paths relative to the configuration YAML, as resolved in `load_yaml()`.
- `parse_color()` accepts `#RRGGBB` or three normalized `[0, 1]` or `[0, 255]` RGB channels.
- Missing textures fall back to the configured `Body.display_color`, then to `Body.color()` based on body kind.
- The camera tracks `OrbitalRenderer.tracked` by body index and can target a collision midpoint. Rendering positions are normalized relative to the camera target and distance.
- Pygame event handling and all keyboard/mouse bindings live in `OrbitalRenderer.handle_events()`. The HUD text and controls in `draw_scene()` are user-facing and should stay synchronized with those bindings.
- Runtime messages are printed and appended to `logs.txt` by `log()`; `logs.txt` is ignored by Git.

## Files to Update Together

- Changes to the top-level CLI or default configuration path can require updates in `main.py`, `README.md`, `build_linux.sh`, `build_windows.ps1`, and `orbital-sim.spec`.
- Changes to body YAML fields can require matching changes in `load_yaml()` and the `Body` dataclass.
- Changes to the simulation state or stepping behavior can affect `Simulation.advance()`, `rk4_step()`, collision handling, and the camera/HUD state.
