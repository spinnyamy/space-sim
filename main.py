from __future__ import annotations

import math
import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
import yaml


G = 6.67430e-11
AU = 149597870700.0
DAY = 86400.0
YEAR = 365.25 * DAY
MAX_INTEGRATION_STEP = DAY / 96.0
MAX_INTEGRATION_SUBSTEPS = 100
MAX_WARP_SUBSTEPS = 1000
MAX_WARP_SPEED = 100.0 * YEAR
MAX_BODIES = 200
J2000_JD = 2451545.0
SECONDS_PER_JULIAN_CENTURY = 36525.0 * DAY


@dataclass
class Body:
    name: str
    kind: str
    parent_name: str | None
    mass: float
    radius_m: float
    mu: float
    elements: dict
    pos: np.ndarray
    vel: np.ndarray
    texture_path: Path | None
    display_color: tuple[float, float, float] | None

    @property
    def color(self) -> tuple[float, float, float]:
        if self.display_color is not None:
            return self.display_color
        kind = (self.kind or "").lower()
        if kind == "star":
            return (1.0, 1.0, 1.0)
        if kind == "blackhole" or "black hole" in kind:
            return (0.02, 0.02, 0.02)
        if kind in ("planet", "terrestrial", "moon"):
            return (0.55, 0.36, 0.20)
        if kind in ("gas giant", "gas_giant"):
            return (1.0, 0.82, 0.25)
        return (0.55, 0.36, 0.20)


def parse_color(value: object) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("map_view_body_hex", "body_hex", "hex", "map_view_body_rgb", "body_rgb", "rgb"):
            if key in value:
                return parse_color(value[key])
    if isinstance(value, str) and value.startswith("#") and len(value) == 7:
        try:
            return tuple(int(value[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
        except ValueError as exc:
            raise ValueError(f"Invalid color value: {value}") from exc
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            channels = tuple(float(channel) for channel in value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid color value: {value}") from exc
        if not all(math.isfinite(channel) for channel in channels):
            raise ValueError(f"Invalid color value: {value}")
        scale = 255.0 if max(channels) > 1.0 else 1.0
        if any(channel < 0.0 or channel > scale for channel in channels):
            raise ValueError(f"Color channels are outside the valid range: {value}")
        return tuple(channel / scale for channel in channels)
    raise ValueError(f"Color must be a #RRGGBB string or a three-channel list: {value}")


def vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def solve_kepler(M: float, e: float) -> float:
    M = (M + math.pi) % (2.0 * math.pi) - math.pi
    E = M if e < 0.8 else math.pi
    for _ in range(12):
        E -= (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    return E


def orbital_state(a_km: float, e: float, inc_deg: float, node_deg: float,
                  arg_deg: float, mean_anomaly_deg: float, mu: float,
                  parent_pos: np.ndarray, parent_vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not a_km:
        return parent_pos.copy(), parent_vel.copy()
    a = a_km * 1000.0
    i = math.radians(inc_deg)
    O = math.radians(node_deg)
    w = math.radians(arg_deg)
    M = math.radians(mean_anomaly_deg)
    E = solve_kepler(M, e)
    x = a * (math.cos(E) - e)
    y = a * math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(E)
    n = math.sqrt(mu / (a ** 3))
    vx = -a * n * math.sin(E) / (1.0 - e * math.cos(E))
    vy = a * n * math.sqrt(max(0.0, 1.0 - e * e)) * math.cos(E) / (1.0 - e * math.cos(E))

    cw, sw = math.cos(w), math.sin(w)
    cO, sO = math.cos(O), math.sin(O)
    ci, si = math.cos(i), math.sin(i)
    R = np.array([
        [cw * cO - sw * sO * ci, -sw * cO - cw * sO * ci, sO * si],
        [cw * sO + sw * cO * ci, -sw * sO + cw * cO * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])
    pos = R @ np.array([x, y, 0.0])
    vel = R @ np.array([vx, vy, 0.0])
    return parent_pos + pos, parent_vel + vel


def load_yaml(path: Path) -> list[Body]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("YAML root must be a mapping")

    def appearance(node: dict) -> tuple[Path | None, tuple[float, float, float] | None]:
        texture = node.get("texture")
        texture_path = None
        if texture is not None:
            if not isinstance(texture, str) or not texture.strip():
                raise ValueError(f"Invalid texture path for {node.get('name', 'unnamed body')}")
            texture_path = (path.parent / texture).resolve()
        return texture_path, parse_color(node.get("color"))

    sun = data.get("sun")
    if sun is None:
        sun = data.get("kerbol")
    if sun is None:
        for key, value in data.items():
            if isinstance(value, dict) and value.get("is_center"):
                sun = value
                break
    if sun is None:
        for key, value in data.items():
            if key not in ("metadata",) and isinstance(value, dict):
                if "physical_parameters" in value:
                    sun = value
                    break
    if sun is None:
        raise ValueError("YAML must contain a center body")
    sun_physics = sun.get("physical_parameters") or {}
    bodies: list[Body] = []
    sun_mu = sun_physics.get("gravitational_parameter_km3_s2")
    if sun_mu is None:
        sun_mu = G * float(sun_physics.get("mass_kg", 0.0)) / 1e9
    sun_texture, sun_color = appearance(sun)
    sun_body = Body(
        str(sun.get("name", "Center")), str(sun.get("type", "star")), None,
        float(sun_physics.get("mass_kg", 0.0)),
        float(sun_physics.get("equatorial_radius_km", sun_physics.get("mean_radius_km", 100.0))) * 1000.0,
        float(sun_mu) * 1e9,
        sun.get("orbital_parameters", {}),
        vec3(), vec3(),
        sun_texture, sun_color,
    )
    bodies.append(sun_body)

    def add_node(node: dict, parent: Body) -> None:
        if len(bodies) >= MAX_BODIES:
            return
        components = node.get("binary_components")
        if components is None and node.get("binary"):
            components = node.get("components")
        if isinstance(components, list) and len(components) >= 2:
            add_binary_node(node, components, parent)
            return
        phys = node.get("physical_parameters", {})
        mass = float(phys.get("mass_kg", 0.0) or 0.0)
        radius = float(phys.get("equatorial_radius_km", phys.get("mean_radius_km", 100.0)) or 100.0) * 1000.0
        mu = float(phys.get("gravitational_parameter_km3_s2", 0.0) or 0.0) * 1e9
        elements = node.get("orbital_parameters", {})
        pos, vel = orbital_state(
            float(elements.get("semi_major_axis_km", 0.0) or 0.0),
            float(elements.get("eccentricity", 0.0) or 0.0),
            float(elements.get("inclination_deg", 0.0) or 0.0),
            float(elements.get("longitude_of_ascending_node_deg", 0.0) or 0.0),
            float(elements.get("argument_of_periapsis_deg", 0.0) or 0.0),
            float(elements.get("mean_anomaly_deg", 0.0) or 0.0),
            parent.mu if parent.mu else G * parent.mass,
            parent.pos, parent.vel,
        )
        kind = str(node.get("type", "terrestrial"))
        texture_path, display_color = appearance(node)
        body = Body(
            str(node["name"]), kind, parent.name, mass, radius, mu or G * mass,
            elements, pos, vel, texture_path, display_color,
        )
        bodies.append(body)
        for moon in node.get("moons", []) or []:
            add_node(moon, body)
        for moon in node.get("satellites", []) or []:
            add_node(moon, body)

    def add_binary_node(binary: dict, components: list[dict], parent: Body) -> None:
        if len(bodies) + 2 > MAX_BODIES:
            return
        parsed: list[tuple[str, str, float, float, dict, dict, tuple[float, float, float] | None, Path | None]] = []
        for node in components[:2]:
            phys = node.get("physical_parameters", {})
            mass = float(phys.get("mass_kg", 0.0) or 0.0)
            radius = float(phys.get("equatorial_radius_km", phys.get("mean_radius_km", 100.0)) or 100.0) * 1000.0
            mu = float(phys.get("gravitational_parameter_km3_s2", 0.0) or 0.0) * 1e9
            elements = node.get("orbital_parameters", {})
            kind = str(node.get("type", "star"))
            texture_path, display_color = appearance(node)
            parsed.append((
                str(node.get("name", "Binary component")),
                kind,
                mass,
                radius,
                elements,
                phys,
                display_color,
                texture_path,
            ))
        first, second = parsed[0], parsed[1]
        total_mass = first[2] + second[2]
        if total_mass <= 0:
            total_mass = 1.0
        elements = binary.get("orbital_parameters", second[4])
        rel_pos, rel_vel = orbital_state(
            float(elements.get("semi_major_axis_km", 0.0) or 0.0),
            float(elements.get("eccentricity", 0.0) or 0.0),
            float(elements.get("inclination_deg", 0.0) or 0.0),
            float(elements.get("longitude_of_ascending_node_deg", 0.0) or 0.0),
            float(elements.get("argument_of_periapsis_deg", 0.0) or 0.0),
            float(elements.get("mean_anomaly_deg", 0.0) or 0.0),
            G * total_mass,
            vec3(), vec3(),
        )
        first_fraction = second[2] / total_mass
        second_fraction = first[2] / total_mass
        first_pos = parent.pos - rel_pos * first_fraction
        second_pos = parent.pos + rel_pos * second_fraction
        first_vel = parent.vel - rel_vel * first_fraction
        second_vel = parent.vel + rel_vel * second_fraction
        for component, pos, vel, fraction in (
            (first, first_pos, first_vel, first_fraction),
            (second, second_pos, second_vel, second_fraction),
        ):
            name, kind, mass, radius, elements, phys, display_color, texture_path = component
            mu = float(phys.get("gravitational_parameter_km3_s2", 0.0) or 0.0) * 1e9
            body = Body(
                name, kind, parent.name, mass, radius, mu or G * mass,
                elements, pos.copy(), vel.copy(), texture_path, display_color,
            )
            bodies.append(body)
        for moon in binary.get("moons", []) or binary.get("satellites", []) or []:
            add_node(moon, bodies[-1])

    components = sun.get("binary_components")
    if components is None and sun.get("binary"):
        components = sun.get("components")
    if isinstance(components, list) and len(components) >= 2:
        add_binary_node(sun, components, sun_body)
        bodies.remove(sun_body)

    for planet in sun.get("planets", []) or sun.get("bodies", []) or sun.get("binary_systems", []) or []:
        add_node(planet, sun_body)
    for system in data.get("binary_systems", []) or []:
        add_node(system, sun_body)
    return bodies[:MAX_BODIES]


def accelerations(bodies: list[Body]) -> np.ndarray:
    n = len(bodies)
    acc = np.zeros((n, 3), dtype=np.float64)
    softening = 1000.0
    for i in range(n):
        for j in range(i + 1, n):
            delta = bodies[j].pos - bodies[i].pos
            dist2 = float(np.dot(delta, delta)) + softening * softening
            inv_dist3 = 1.0 / (dist2 * math.sqrt(dist2))
            acc[i] += G * bodies[j].mass * delta * inv_dist3
            acc[j] -= G * bodies[i].mass * delta * inv_dist3
    return acc


def rk4_step(bodies: list[Body], dt: float) -> None:
    y0 = np.array([np.r_[b.pos, b.vel] for b in bodies], dtype=np.float64)

    def deriv(y: np.ndarray) -> np.ndarray:
        out = np.zeros_like(y)
        out[:, :3] = y[:, 3:]
        n = len(y)
        for i in range(n):
            for j in range(i + 1, n):
                d = y[j, :3] - y[i, :3]
                r2 = float(np.dot(d, d)) + 1000.0 * 1000.0
                f = 1.0 / (r2 * math.sqrt(r2))
                out[i, 3:] += G * bodies[j].mass * d * f
                out[j, 3:] -= G * bodies[i].mass * d * f
        return out

    k1 = deriv(y0)
    k2 = deriv(y0 + 0.5 * dt * k1)
    k3 = deriv(y0 + 0.5 * dt * k2)
    k4 = deriv(y0 + dt * k3)
    y1 = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    for i, body in enumerate(bodies):
        body.pos = y1[i, :3].copy()
        body.vel = y1[i, 3:].copy()


class Simulation:
    def __init__(self, yaml_path: Path):
        self.bodies = load_yaml(yaml_path)
        self.sim_time = self.load_epoch(yaml_path)
        self.speed = DAY
        self.paused = False
        self.step_requested = False
        self.collided: set[str] = set()
        self.past: list[list[tuple[float, np.ndarray]]] = [[] for _ in self.bodies]
        self.last_past_sample = time.monotonic()
        self.max_speed = MAX_WARP_SPEED
        self.warp_target_jd: float | None = None
        self.warp_started_at = 0.0

    def load_epoch(self, yaml_path: Path) -> float:
        try:
            with yaml_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
            epoch = metadata.get("epoch")
            if epoch is not None:
                text = str(epoch).lower()
                if "j2000" in text:
                    return J2000_JD
                if "0s" in text or "ksp" in text:
                    return J2000_JD
        except (OSError, yaml.YAMLError):
            pass
        return J2000_JD

    def seconds_to_date(self, seconds: float) -> float:
        return J2000_JD + seconds / DAY

    def advance(self, dt_real: float) -> None:
        if self.paused and not self.step_requested:
            return
        dt = self.speed * dt_real
        if dt > 0:
            if self.warp_target_jd is not None:
                remaining = (self.warp_target_jd - self.sim_time) * DAY
                if remaining <= 0:
                    self.sim_time = self.warp_target_jd
                    self.warp_target_jd = None
                    self.speed = DAY
                    log(f"Jump complete at {format_jd(self.sim_time)}")
                    remaining = 0.0
                elif dt > remaining:
                    dt = remaining
            substeps = min(
                MAX_WARP_SUBSTEPS if self.warp_target_jd is not None else MAX_INTEGRATION_SUBSTEPS,
                max(
                    1,
                    math.ceil(abs(dt) / (
                        YEAR / 12.0 if self.warp_target_jd is not None else MAX_INTEGRATION_STEP
                    )),
                ),
            )
            for _ in range(substeps):
                rk4_step(self.bodies, dt / substeps)
            self.sim_time += dt / DAY
            self.check_collisions()
            if self.warp_target_jd is not None and abs(self.warp_target_jd - self.sim_time) <= 1e-9:
                self.sim_time = self.warp_target_jd
                self.warp_target_jd = None
                self.speed = DAY
                log(f"Jump complete at {format_jd(self.sim_time)}")
        self.step_requested = False
        now = time.monotonic()
        if now - self.last_past_sample > 0.1:
            for i, body in enumerate(self.bodies):
                self.past[i].append((now, body.pos.copy()))
                cutoff = now - 60.0
                self.past[i] = [(t, p) for t, p in self.past[i] if t >= cutoff]
            self.last_past_sample = now

    def check_collisions(self) -> None:
        if self.collided:
            return
        hit: set[str] = set()
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                a, b = self.bodies[i], self.bodies[j]
                if np.linalg.norm(a.pos - b.pos) <= (a.radius_m + b.radius_m):
                    hit.update((a.name, b.name))
        if hit:
            self.collided = hit
            self.paused = True
            log(f"COLLISION at {format_jd(self.sim_time)}: {', '.join(sorted(hit))}")

    def set_speed(self, speed: float) -> None:
        if self.warp_target_jd is not None:
            return
        self.speed = min(self.max_speed, max(1.0, float(speed)))

    def warp_to_date(self, jd: float) -> None:
        if not math.isfinite(jd):
            raise ValueError("Jump target must be finite")
        if jd == self.sim_time:
            self.speed = DAY
            self.warp_target_jd = None
            return
        self.warp_target_jd = jd
        self.warp_started_at = time.monotonic()
        self.paused = False
        self.speed = self.max_speed
        log(
            f"Jumping from {format_jd(self.sim_time)} to {format_jd(jd)} "
            f"at {self.speed / YEAR:.3g} years/s"
        )


def jd_to_datetime(jd: float) -> datetime:
    total = jd + 0.5
    Z = int(total)
    F = total - Z
    if Z < 2299161:
        A = Z
    else:
        alpha = int((Z - 1867216.25) / 36524.25)
        A = Z + 1 + alpha - int(alpha / 4)
    B = A + 1524
    C = int((B - 122.1) / 365.25)
    D = int(365.25 * C)
    E = int((B - D) / 30.6001)
    day = B - D - int(30.6001 * E) + F
    month = E - 1 if E < 14 else E - 13
    year = C - 4716 if month > 2 else C - 4715
    if year < 1:
        text = f"{abs(year):06d} BC"
    else:
        text = f"{year:07d}"
    d = int(day)
    frac = day - d
    hour = int(frac * 24)
    minute = int((frac * 24 - hour) * 60)
    second = int((((frac * 24 - hour) * 60) - minute) * 60)
    return datetime(year if year >= 1 else 1, month, d, hour, minute, second)


def format_jd(jd: float) -> str:
    try:
        dt = jd_to_datetime(jd)
        if dt.year == 1:
            year = int((jd - J2000_JD) / 365.25) + 2000
            return f"{year} (approx)"
        return dt.isoformat(sep=" ")
    except Exception:
        year = int((jd - J2000_JD) / 365.25) + 2000
        return f"{year:+d}"


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    try:
        with open("logs.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


class OrbitalRenderer:
    def __init__(self, sim: Simulation):
        pygame.init()
        pygame.display.set_caption("Orbital Simulation")
        self.resolution = (1280, 720)
        self.screen = pygame.display.set_mode(self.resolution, pygame.DOUBLEBUF | pygame.OPENGL | pygame.RESIZABLE)
        self.font = pygame.font.SysFont("DejaVu Sans", 16)
        self.clock = pygame.time.Clock()
        self.sim = sim
        self.camera_distance = 3.0e11
        self.camera_yaw = 0.45
        self.camera_pitch = 0.65
        self.tracked = 0
        self.dragging = False
        self.command = ""
        self.command_active = False
        self.running = True
        self.textures: dict[tuple[str, tuple[int, int, int]], tuple[int, int, int]] = {}
        self.body_textures: dict[int, int] = {}
        self.setup_gl()
        self.load_body_textures()

    def setup_gl(self) -> None:
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glClearColor(0.015, 0.015, 0.035, 1.0)

    def camera_target(self) -> np.ndarray:
        if self.sim.collided:
            collided = [body.pos for body in self.sim.bodies if body.name in self.sim.collided]
            if collided:
                target = np.mean(collided, axis=0)
                spread = max(float(np.linalg.norm(pos - target)) for pos in collided)
                self.camera_distance = max(self.camera_distance, spread * 3.0)
                return target
        if 0 <= self.tracked < len(self.sim.bodies):
            return self.sim.bodies[self.tracked].pos
        return vec3()

    def project_scale(self) -> float:
        target = self.camera_target()
        radius = max(1.0, float(np.linalg.norm(target)))
        return self.camera_distance / max(radius, 1.0)

    def visual_position(self, pos: np.ndarray) -> np.ndarray:
        target = self.camera_target()
        return (pos - target) / max(self.camera_distance / 1.5, 1e6)

    def load_body_textures(self) -> None:
        self.body_textures.clear()
        for body in self.sim.bodies:
            if body.texture_path is None:
                continue
            try:
                surface = pygame.image.load(str(body.texture_path)).convert_alpha()
                width, height = surface.get_size()
                texture_id = glGenTextures(1)
                glBindTexture(GL_TEXTURE_2D, texture_id)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                glTexImage2D(
                    GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0,
                    GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surface, "RGBA", True),
                )
                self.body_textures[id(body)] = texture_id
            except (OSError, pygame.error) as exc:
                log(f"Could not load texture for {body.name} from {body.texture_path}: {exc}; using color")

    def draw_text(
        self,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int] = (255, 255, 255),
        center: bool = False,
    ) -> None:
        key = (text, color)
        cached = self.textures.get(key)
        if cached is None:
            surface = self.font.render(text, True, color)
            width, height = surface.get_size()
            texture_id = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, texture_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(
                GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0,
                GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surface, "RGBA", True),
            )
            cached = (texture_id, width, height)
            if len(self.textures) >= 256:
                _, (expired_id, _, _) = self.textures.popitem()
                glDeleteTextures([expired_id])
            self.textures[key] = cached
        texture_id, width, height = cached
        if center:
            x -= width // 2
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glColor4f(1.0, 1.0, 1.0, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 1.0)
        glVertex2f(x, y)
        glTexCoord2f(1.0, 1.0)
        glVertex2f(x + width, y)
        glTexCoord2f(1.0, 0.0)
        glVertex2f(x + width, y + height)
        glTexCoord2f(0.0, 0.0)
        glVertex2f(x, y + height)
        glEnd()
        glDisable(GL_TEXTURE_2D)

    def draw_panel(self, x: int, y: int, width: int, height: int) -> None:
        glDisable(GL_TEXTURE_2D)
        glColor4f(0.015, 0.02, 0.04, 0.88)
        glBegin(GL_QUADS)
        glVertex2f(x, y)
        glVertex2f(x + width, y)
        glVertex2f(x + width, y + height)
        glVertex2f(x, y + height)
        glEnd()

    def begin_3d(self) -> None:
        w, h = self.screen.get_size()
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, w / max(1, h), 1e-3, 100.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        cx = math.cos(self.camera_pitch) * math.cos(self.camera_yaw)
        cy = math.sin(self.camera_pitch)
        cz = math.cos(self.camera_pitch) * math.sin(self.camera_yaw)
        eye = np.array([cx, cy, cz]) * 1.8
        gluLookAt(eye[0], eye[1], eye[2], 0, 0, 0, 0, 1, 0)

    def draw_sphere(
        self,
        pos: np.ndarray,
        radius: float,
        color: tuple[float, float, float],
        texture_id: int | None = None,
    ) -> None:
        vp = self.visual_position(pos)
        apparent = radius / max(self.camera_distance / 1.5, 1e6)
        glPushMatrix()
        glTranslatef(float(vp[0]), float(vp[1]), float(vp[2]))
        if texture_id is None:
            glDisable(GL_TEXTURE_2D)
            glColor4f(*color, 1.0)
        else:
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, texture_id)
            glColor4f(*color, 1.0)
        quadric = gluNewQuadric()
        gluQuadricTexture(quadric, GL_TRUE if texture_id is not None else GL_FALSE)
        gluSphere(quadric, apparent, 12, 8)
        gluDeleteQuadric(quadric)
        glPopMatrix()
        glDisable(GL_TEXTURE_2D)

    def draw_lines(self) -> None:
        now = time.monotonic()
        for i, body in enumerate(self.sim.bodies):
            samples = self.sim.past[i]
            if len(samples) > 1:
                glBegin(GL_LINE_STRIP)
                for t, pos in samples:
                    alpha = max(0.05, min(1.0, (t - (now - 60.0)) / 60.0))
                    vp = self.visual_position(pos)
                    glColor4f(0.35, 0.65, 1.0, alpha)
                    glVertex3f(float(vp[0]), float(vp[1]), float(vp[2]))
                glEnd()

        # A short Keplerian future preview: one minute of real time at the current warp.
        preview = 60.0 * self.sim.speed
        for body in self.sim.bodies:
            if body.parent_name is None:
                continue
            parent = next((b for b in self.sim.bodies if b.name == body.parent_name), None)
            if not parent:
                continue
            mu = G * (parent.mass + body.mass)
            rel = body.pos - parent.pos
            v = body.vel - parent.vel
            r0 = np.linalg.norm(rel)
            if r0 == 0:
                continue
            h = np.cross(rel, v)
            h2 = float(np.dot(h, h))
            if h2 == 0:
                continue
            glBegin(GL_LINE_STRIP)
            for k in range(41):
                dt = preview * k / 40.0
                # approximate extrapolation with an osculating straight segment
                pos = parent.pos + rel + v * dt - 0.5 * mu * rel / (r0 ** 3) * dt * dt
                vp = self.visual_position(pos)
                glColor4f(0.8, 0.55, 0.25, 0.65)
                glVertex3f(float(vp[0]), float(vp[1]), float(vp[2]))
            glEnd()

    def draw_reference_frame(self) -> None:
        if not 0 <= self.tracked < len(self.sim.bodies):
            return
        origin = self.visual_position(self.sim.bodies[self.tracked].pos)
        axes = (
            (np.array([1.0, 0.0, 0.0]), (1.0, 0.2, 0.2)),
            (np.array([0.0, 1.0, 0.0]), (0.2, 1.0, 0.2)),
            (np.array([0.0, 0.0, 1.0]), (0.2, 0.4, 1.0)),
        )
        glDisable(GL_DEPTH_TEST)
        glBegin(GL_LINES)
        for axis, color in axes:
            glColor4f(*color, 0.9)
            glVertex3f(float(origin[0]), float(origin[1]), float(origin[2]))
            endpoint = origin + axis * 0.22
            glVertex3f(float(endpoint[0]), float(endpoint[1]), float(endpoint[2]))
        glEnd()
        glEnable(GL_DEPTH_TEST)

    def draw_scene(self) -> None:
        glEnable(GL_DEPTH_TEST)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.begin_3d()
        self.draw_lines()
        self.draw_reference_frame()
        for i, body in enumerate(self.sim.bodies):
            texture_id = self.body_textures.get(id(body))
            if body.name in self.sim.collided:
                color = (1.0, 0.0, 0.0)
            else:
                color = (1.0, 1.0, 1.0) if texture_id is not None else body.color
            self.draw_sphere(body.pos, body.radius_m, color, texture_id)

        width, height = self.screen.get_size()
        label_positions = []
        for body in self.sim.bodies:
            vp = self.visual_position(body.pos)
            screen_x, screen_y, depth = gluProject(float(vp[0]), float(vp[1]), float(vp[2]))
            if not 0.0 <= depth <= 1.0:
                continue
            x = int(round(screen_x))
            y = int(round(height - screen_y))
            if -100 <= x <= width + 100 and -40 <= y <= height + 40:
                label_positions.append((body.name, x, y))

        glDisable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(0, width, height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        for name, x, y in label_positions:
            self.draw_text(name, x, y - 22, center=True)

        speed_label = "real-time" if self.sim.speed == 1.0 else f"{self.sim.speed:.3g} seconds/s"
        if self.sim.speed >= DAY:
            speed_label = f"{self.sim.speed / DAY:.3g} days/s"
        if self.sim.speed >= 365.25 * DAY:
            speed_label = f"{self.sim.speed / YEAR:.3g} years/s"
        tracked_name = (
            " + ".join(sorted(self.sim.collided))
            if self.sim.collided
            else self.sim.bodies[self.tracked].name if 0 <= self.tracked < len(self.sim.bodies) else "Free"
        )
        state = "PAUSED" if self.sim.paused else "RUNNING"
        if self.sim.collided:
            state = "COLLISION PAUSED"
        self.draw_panel(0, 0, width, 64)
        self.draw_text(f"Time: {format_jd(self.sim.sim_time)}", 14, 8)
        self.draw_text(f"Speed: {speed_label}  |  {state}", 14, 34)
        self.draw_text(tracked_name, width // 2, 20, center=True)
        self.draw_panel(0, height - 76, width, 76)
        self.draw_text("SIMULATION  T: cycle focus   + / -: speed   P: pause   .: step   F: forward date", 14, height - 57)
        self.draw_text("MOVEMENT  Mouse drag: orbit   Wheel / W / S: zoom   A / D: rotate   0-9: focus   Q / Esc: quit", 14, height - 31)
        if self.command_active:
            self.draw_panel(0, height - 112, width, 36)
            self.draw_text(f"Forward (YYYY-MM-DD, JD, or +/-years): {self.command}", 14, height - 105)

    def parse_forward(self, text: str) -> float | None:
        text = text.strip()
        # A whole integer is a calendar year: 2026 means 2026-01-01.
        try:
            if text.lstrip("-+").isdigit():
                year = int(text)
                if year >= 1000000 and "+" not in text:
                    return float(year)
                if abs(year) <= 10000000:
                    y = year if year > 0 else year + 1
                    if y <= 0:
                        y = 1
                    a = (14 - 1) // 12
                    y2 = y + 4800 - a
                    m2 = 1 + 12 * a - 3
                    jd = 1 + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 - y2 // 100 + y2 // 400 - 32045
                    # The Gregorian conversion is for AD; BC needs astronomical-year
                    # numbering, which is represented directly through J2000 below.
                    if year <= 0:
                        return J2000_JD + year * 365.25
                    return float(jd - 0.5)
                return J2000_JD + year * 365.25
        except (ValueError, OverflowError):
            pass
        try:
            if "-" in text and len(text) >= 8:
                dt = datetime.fromisoformat(text)
                y, m, d = dt.year, dt.month, dt.day
                a = (14 - m) // 12
                y2 = y + 4800 - a
                m2 = m + 12 * a - 3
                jd = d + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 - y2 // 100 + y2 // 400 - 32045
                return float(jd - 0.5) + dt.hour / 24.0 + dt.minute / 1440.0 + dt.second / 86400.0
        except ValueError:
            pass
        try:
            return J2000_JD + float(text) * DAY
        except ValueError:
            return None

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.resolution = (event.w, event.h)
                self.screen = pygame.display.set_mode(self.resolution, pygame.DOUBLEBUF | pygame.OPENGL | pygame.RESIZABLE)
                self.setup_gl()
                self.textures.clear()
                self.load_body_textures()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self.dragging = True
                elif event.button == 4:
                    self.camera_distance = max(1e5, self.camera_distance * 0.82)
                elif event.button == 5:
                    self.camera_distance = min(1e13, self.camera_distance * 1.22)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.dragging = False
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                dx, dy = event.rel
                self.camera_yaw += dx * 0.005
                self.camera_pitch = max(-1.5, min(1.5, self.camera_pitch + dy * 0.005))
            elif event.type == pygame.KEYDOWN:
                if self.command_active:
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        jd = self.parse_forward(self.command)
                        if jd is not None:
                            self.sim.warp_to_date(jd)
                            log(f"Forwarded simulation to {format_jd(jd)}")
                        else:
                            log(f"Invalid forward date: {self.command}")
                        self.command = ""
                        self.command_active = False
                    elif event.key == pygame.K_ESCAPE:
                        self.command = ""
                        self.command_active = False
                    elif event.key == pygame.K_BACKSPACE:
                        self.command = self.command[:-1]
                    else:
                        self.command += event.unicode
                else:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        self.running = False
                    elif event.key == pygame.K_F11:
                        pygame.display.toggle_fullscreen()
                    elif event.key == pygame.K_w:
                        self.camera_distance = max(1e5, self.camera_distance * 0.82)
                    elif event.key == pygame.K_s:
                        self.camera_distance = min(1e13, self.camera_distance * 1.22)
                    elif event.key == pygame.K_a:
                        self.camera_yaw -= 0.12
                    elif event.key == pygame.K_d:
                        self.camera_yaw += 0.12
                    elif event.key == pygame.K_p:
                        self.sim.paused = not self.sim.paused
                    elif event.key == pygame.K_PERIOD:
                        self.sim.step_requested = True
                        self.sim.paused = True
                        self.sim.advance(1.0 / self.sim.speed)
                    elif event.key in (pygame.K_PLUS, pygame.K_KP_PLUS) or event.unicode == "+":
                        self.sim.set_speed(self.sim.speed * 2.0)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS) or event.unicode == "-":
                        self.sim.set_speed(self.sim.speed / 2.0)
                    elif event.key == pygame.K_LEFTBRACKET:
                        self.sim.set_speed(self.sim.speed / 2.0)
                    elif event.key == pygame.K_RIGHTBRACKET:
                        self.sim.set_speed(self.sim.speed * 2.0)
                    elif event.key == pygame.K_t:
                        self.tracked = (self.tracked + 1) % len(self.sim.bodies)
                    elif event.key == pygame.K_f:
                        self.command_active = True
                    elif pygame.K_0 <= event.key <= pygame.K_9:
                        index = event.key - pygame.K_0
                        if index < len(self.sim.bodies):
                            self.tracked = index

    def run(self) -> None:
        log(f"Started Orbital Simulation with {len(self.sim.bodies)} bodies")
        performance_checked = time.monotonic()
        while self.running:
            self.handle_events()
            dt = min(0.05, self.clock.tick(60) / 1000.0)
            fps = self.clock.get_fps()
            if fps > 0 and fps < 30:
                dt *= max(0.25, fps / 30.0)
            self.sim.advance(dt)
            self.draw_scene()
            pygame.display.flip()
            now = time.monotonic()
            if now - performance_checked >= 3.0:
                if fps > 0 and fps < 30:
                    old_speed = self.sim.speed
                    if self.sim.warp_target_jd is None:
                        self.sim.set_speed(old_speed * 0.8)
                    if self.sim.speed < old_speed:
                        log(
                            f"DEBUG: Low render FPS ({fps:.1f}); reduced time warp "
                            f"from {old_speed:.3g} to {self.sim.speed:.3g} seconds/s"
                        )
                performance_checked = now
        pygame.quit()


def display_available() -> bool:
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def choose_yaml(folder: Path) -> Path | None:
    candidates = sorted(folder.glob("*.yaml"), key=lambda p: p.stem.lower()) if folder.exists() else []
    if not candidates:
        raise FileNotFoundError(f"No YAML files found in {folder}")

    pygame.init()
    pygame.display.set_caption("Orbital Simulation - Select System")
    screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
    font = pygame.font.SysFont("DejaVu Sans", 22)
    title_font = pygame.font.SysFont("DejaVu Sans", 34, bold=True)
    clock = pygame.time.Clock()
    selected = 0

    def readable_name(path: Path) -> str:
        name = path.stem.replace("_", " ").replace("-", " ")
        return " ".join(part.capitalize() for part in name.split())

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return None
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit()
                    return None
                if event.key == pygame.K_UP:
                    selected = (selected - 1) % len(candidates)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(candidates)
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    pygame.quit()
                    return candidates[selected]

        screen.fill((8, 10, 22))
        screen.blit(title_font.render("Choose a configuration to launch", True, (255, 255, 255)), (40, 35))
        screen.blit(font.render("Use UP/DOWN and ENTER to launch; ESC to quit", True, (180, 190, 210)), (40, 82))
        y = 140
        for i, path in enumerate(candidates):
            color = (255, 220, 100) if i == selected else (220, 225, 235)
            prefix = "> " if i == selected else "  "
            label = f"{readable_name(path)} ({path.name})"
            screen.blit(font.render(prefix + label, True, color), (55, y))
            y += 42
        pygame.display.flip()
        clock.tick(30)


def run_console(sim: Simulation, seconds: float) -> int:
    log(f"DEBUG: No display detected; running console mode with {len(sim.bodies)} bodies")
    print("Orbital Simulation console mode")
    print(f"Bodies: {len(sim.bodies)}")
    for body in sim.bodies:
        print(f"{body.name}: pos_m={body.pos.tolist()} vel_m_s={body.vel.tolist()}")

    start = time.monotonic()
    last_report = start
    while seconds <= 0 or time.monotonic() - start < seconds:
        now = time.monotonic()
        sim.advance(min(0.05, now - last_report))
        if now - last_report >= 1.0:
            print(
                f"Time: {format_jd(sim.sim_time)} "
                f"bodies={len(sim.bodies)} "
                f"speed={sim.speed / DAY:.3g} days/s"
            )
            log(
                f"DEBUG: Console state jd={sim.sim_time:.6f} "
                f"bodies={len(sim.bodies)} speed={sim.speed:.3g}"
            )
            last_report = now
        time.sleep(0.01)
    return 0


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run the orbital simulation.")
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        help="YAML configuration file (textures are resolved relative to this file)",
    )
    parser.add_argument(
        "--headless-seconds",
        type=float,
        default=None,
        help="Run console mode for this many seconds when no display is available",
    )
    args = parser.parse_args(argv)
    if args.config is not None:
        yaml_path = args.config.expanduser().resolve()
    else:
        app_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else root
        bundled_dir = getattr(sys, "_MEIPASS", None)
        if getattr(sys, "frozen", False) and bundled_dir:
            yaml_folder = Path(bundled_dir) / "orbital-data-yaml"
        else:
            yaml_folder = root / "orbital-data-yaml"
        if display_available() and yaml_folder.exists():
            try:
                yaml_path = choose_yaml(yaml_folder)
            except (OSError, pygame.error) as exc:
                log(f"Could not open YAML menu: {exc}")
                yaml_path = yaml_folder / "solar_system_orbital_parameters.yaml"
            if yaml_path is None:
                log("Configuration selection cancelled")
                return 0
        else:
            yaml_path = yaml_folder / "solar_system_orbital_parameters.yaml"
            if not yaml_path.exists():
                yaml_path = app_dir / "solar_system_orbital_parameters.yaml"
        bundled_dir = getattr(sys, "_MEIPASS", None)
        if not yaml_path.exists() and bundled_dir:
            yaml_path = Path(bundled_dir) / "solar_system_orbital_parameters.yaml"
    if not yaml_path.exists():
        log(f"Missing YAML configuration: {yaml_path}")
        return 2
    try:
        sim = Simulation(yaml_path)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        log(f"Failed to load YAML {yaml_path}: {exc}")
        print(f"Failed to load YAML {yaml_path}: {exc}", file=sys.stderr)
        return 2
    log(f"Loaded YAML system {yaml_path} with {len(sim.bodies)} bodies")
    if not display_available():
        seconds = args.headless_seconds
        if seconds is None:
            env_seconds = os.environ.get("SPACE_SIM_HEADLESS_SECONDS")
            try:
                seconds = float(env_seconds) if env_seconds is not None else 10.0
            except ValueError:
                seconds = 10.0
        return run_console(sim, seconds)
    try:
        renderer = OrbitalRenderer(sim)
        renderer.run()
        log("Orbital Simulation closed")
    except (pygame.error, ValueError, RuntimeError) as exc:
        log(f"DEBUG: Renderer failed, falling back to console: {exc}")
        print(f"Renderer failed, using console: {exc}", file=sys.stderr)
        seconds = args.headless_seconds
        if seconds is None:
            seconds = 10.0
        return run_console(sim, seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
