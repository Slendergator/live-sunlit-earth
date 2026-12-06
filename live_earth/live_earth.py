#!/usr/bin/env python3
"""Live Earth - a maximized Tkinter globe lit by the real Sun.

The whole visible Earth is drawn from NASA Blue Marble imagery.  The day/night
terminator comes from the NOAA/Meeus low-precision solar model, evaluated at
the computer's current UTC clock, so the bright side of the globe is where the
Sun is actually overhead right now.

Controls
    drag                 spin the globe
    move over globe      sample sunlight at that location
    double-click / S     return to the sun-following view
    arrow keys           nudge the view
    F11                  toggle fullscreen
    Esc                  leave fullscreen, or close the window

    python live_earth.py

No network connection is used at runtime.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import math
import os
import queue
import random
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageTk
except Exception as _exc:  # pragma: no cover - only on a broken install
    np = None  # type: ignore[assignment]
    Image = ImageDraw = ImageTk = None  # type: ignore[assignment]
    _IMPORT_ERROR: BaseException | None = _exc
else:
    _IMPORT_ERROR = None

import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox

try:
    from numba import njit, prange
except Exception:  # optional acceleration; the numpy path still works
    njit = None
    prange = None


# ---------------------------------------------------------------------------
# Paths, constants and palette
# ---------------------------------------------------------------------------
APP_NAME = "Live Earth"
APP_DIR = Path(__file__).resolve().parent
ASSET_DIR = APP_DIR / "assets"
DAY_TEXTURE = ASSET_DIR / "earth_day_2048.jpg"
NIGHT_TEXTURE = ASSET_DIR / "earth_night_2048.jpg"
ERROR_LOG = APP_DIR / "live_earth_error.log"

WINDOW_TITLE = "Live Earth - Sunlight Right Now"
MIN_WIDTH = 1000
MIN_HEIGHT = 640
IDLE_RENDER_SECONDS = 15.0

SPACE = "#02060c"
SPACE_SOFT = "#06101b"
TEXT = "#eaf3fb"
TEXT_SOFT = "#c4d7e6"
MUTED = "#89a0b4"
FAINT = "#637c91"
FAINTER = "#2b3d4e"
GOLD = "#ffc65c"
GOLD_SOFT = "#ffd98a"
ORANGE = "#ff8a4c"
LINE = "#172b3d"
ORBIT = "#12293c"
BLUE = "#5cb8ff"

FONT_SANS = "Segoe UI"
FONT_SEMI = "Segoe UI Semibold"
FONT_LIGHT = "Segoe UI Light"
FONT_MONO = "Consolas"

WEEKDAYS = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
            "SATURDAY", "SUNDAY")
MONTHS = ("JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
          "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def normalize_longitude(degrees: float) -> float:
    """Wrap a longitude into [-180, 180)."""
    return (degrees + 180.0) % 360.0 - 180.0


def smoothstep(edge0: float, edge1: float, value):
    """Scalar/array smoothstep, clipped to the two edges."""
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)  # type: ignore[union-attr]
    return t * t * (3.0 - 2.0 * t)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def tracked(text: str) -> str:
    """Wide, instrument-style letter spacing for tiny captions."""
    return " ".join(text.upper())


def format_lat(value: float) -> str:
    return f"{abs(value):.2f}\N{DEGREE SIGN} {'N' if value >= 0 else 'S'}"


def format_lon(value: float) -> str:
    value = normalize_longitude(value)
    return f"{abs(value):.2f}\N{DEGREE SIGN} {'E' if value >= 0 else 'W'}"


def format_offset(local: dt.datetime) -> str:
    offset = local.utcoffset() or dt.timedelta(0)
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    hours, minutes = divmod(total // 60, 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def local_date_text(local: dt.datetime) -> str:
    return (f"{WEEKDAYS[local.weekday()]}, "
            f"{MONTHS[local.month - 1]} {local.day:02d}")


# ---------------------------------------------------------------------------
# Solar position (NOAA / Meeus low-precision equations)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SolarPosition:
    when_utc: dt.datetime
    declination: float          # degrees, = latitude of the subsolar point
    equation_of_time_min: float
    subsolar_lat: float
    subsolar_lon: float


def solar_position(moment: dt.datetime | None = None) -> SolarPosition:
    """Return the subsolar point at *moment* (UTC if unspecified)."""
    if moment is None:
        moment = utc_now()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.timezone.utc)
    moment = moment.astimezone(dt.timezone.utc)

    jd = moment.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    rad = math.radians

    mean_longitude = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    mean_anomaly = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)

    center = (
        math.sin(rad(mean_anomaly))
        * (1.914602 - t * (0.004817 + 0.000014 * t))
        + math.sin(rad(2.0 * mean_anomaly))
        * (0.019993 - 0.000101 * t)
        + math.sin(rad(3.0 * mean_anomaly)) * 0.000289
    )
    true_longitude = mean_longitude + center
    omega = 125.04 - 1934.136 * t
    apparent_longitude = (true_longitude - 0.00569
                          - 0.00478 * math.sin(rad(omega)))

    mean_obliquity = 23.0 + (
        26.0 + (21.448 - t * (46.815 + t * (0.00059 - 0.001813 * t))) / 60.0
    ) / 60.0
    obliquity = mean_obliquity + 0.00256 * math.cos(rad(omega))

    declination = math.degrees(
        math.asin(math.sin(rad(obliquity))
                  * math.sin(rad(apparent_longitude)))
    )

    y = math.tan(rad(obliquity / 2.0)) ** 2
    equation_of_time = 4.0 * math.degrees(
        y * math.sin(2.0 * rad(mean_longitude))
        - 2.0 * eccentricity * math.sin(rad(mean_anomaly))
        + 4.0 * eccentricity * y * math.sin(rad(mean_anomaly))
        * math.cos(2.0 * rad(mean_longitude))
        - 0.5 * y * y * math.sin(4.0 * rad(mean_longitude))
        - 1.25 * eccentricity * eccentricity
        * math.sin(2.0 * rad(mean_anomaly))
    )

    utc_hours = (moment.hour + moment.minute / 60.0
                 + moment.second / 3600.0
                 + moment.microsecond / 3.6e9)
    subsolar_lon = normalize_longitude(180.0 - 15.0 * utc_hours
                                       - equation_of_time / 4.0)

    return SolarPosition(
        when_utc=moment,
        declination=declination,
        equation_of_time_min=equation_of_time,
        subsolar_lat=declination,
        subsolar_lon=subsolar_lon,
    )


def solar_elevation(lat: float, lon: float, solar: SolarPosition) -> float:
    """Geometric solar elevation in degrees at a surface point."""
    lat_r = math.radians(lat)
    dec_r = math.radians(solar.subsolar_lat)
    hour_angle = math.radians(normalize_longitude(lon - solar.subsolar_lon))
    s = (math.sin(lat_r) * math.sin(dec_r)
         + math.cos(lat_r) * math.cos(dec_r) * math.cos(hour_angle))
    return math.degrees(math.asin(clamp(s, -1.0, 1.0)))


def light_phase(altitude: float) -> str:
    if altitude > 0.0:
        return "DAYLIGHT"
    if altitude > -6.0:
        return "TWILIGHT"
    if altitude > -12.0:
        return "NAUTICAL TWILIGHT"
    if altitude > -18.0:
        return "ASTRONOMICAL TWILIGHT"
    return "NIGHT"


def unit_vector(lat: float, lon: float) -> tuple[float, float, float]:
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    cos_lat = math.cos(lat_r)
    return (cos_lat * math.cos(lon_r),
            cos_lat * math.sin(lon_r),
            math.sin(lat_r))


@dataclass(frozen=True)
class Camera:
    """Orthographic camera looking at a latitude/longitude from space."""
    lat: float
    lon: float
    east: tuple[float, float, float]
    north: tuple[float, float, float]
    toward: tuple[float, float, float]


def camera_basis(lat: float, lon: float) -> Camera:
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    east = (-math.sin(lon_r), math.cos(lon_r), 0.0)
    north = (-math.sin(lat_r) * math.cos(lon_r),
             -math.sin(lat_r) * math.sin(lon_r),
             math.cos(lat_r))
    toward = (math.cos(lat_r) * math.cos(lon_r),
              math.cos(lat_r) * math.sin(lon_r),
              math.sin(lat_r))
    return Camera(lat=lat, lon=lon, east=east, north=north, toward=toward)


def project_vector(vector: tuple[float, float, float],
                   camera: Camera) -> tuple[float, float, float]:
    """Project a world unit vector to screen x, screen y (up), and depth."""
    sx = sum(a * b for a, b in zip(vector, camera.east))
    sy = sum(a * b for a, b in zip(vector, camera.north))
    depth = sum(a * b for a, b in zip(vector, camera.toward))
    return sx, sy, depth


def unproject_point(x: float, y: float, camera: Camera):
    """Return (lat, lon, depth) for a screen point inside the disk, else None.

    Screen coordinates are in the unit disk, x east and y north.
    """
    radius2 = x * x + y * y
    if radius2 > 1.0:
        return None
    z = math.sqrt(max(0.0, 1.0 - radius2))
    vx = x * camera.east[0] + y * camera.north[0] + z * camera.toward[0]
    vy = x * camera.east[1] + y * camera.north[1] + z * camera.toward[1]
    vz = x * camera.east[2] + y * camera.north[2] + z * camera.toward[2]
    return (math.degrees(math.asin(clamp(vz, -1.0, 1.0))),
            math.degrees(math.atan2(vy, vx)),
            z)


def sun_screen_position(view_lat: float, view_lon: float,
                        solar: SolarPosition) -> tuple[float, float, float]:
    sun = unit_vector(solar.subsolar_lat, solar.subsolar_lon)
    return project_vector(sun, camera_basis(view_lat, view_lon))


def follow_view(solar: SolarPosition) -> tuple[float, float]:
    """A framing that keeps the Sun on the disc with a useful night crescent."""
    return (clamp(8.0 + 0.45 * solar.subsolar_lat, -22.0, 30.0),
            normalize_longitude(solar.subsolar_lon + 50.0))


# ---------------------------------------------------------------------------
# Optional Numba acceleration for the per-pixel sphere shader
# ---------------------------------------------------------------------------
if njit is not None:
    @njit(cache=True, fastmath=True, parallel=True, nogil=True)
    def _numba_render_surface(
        out, day, night, size,
        toward_x, toward_y, toward_z,
        east_x, east_y, east_z,
        north_x, north_y, north_z,
        sun_x, sun_y, sun_z,
    ):
        """Write the shaded globe surface into an RGBA uint8 array.

        This is the hot path while dragging.  It mirrors the numpy renderer
        but compiles to native code, so full-resolution frames cost only a few
        milliseconds instead of hundreds.
        """
        height = day.shape[0]
        width = day.shape[1]
        inv_size = 1.0 / size

        marker_sx = east_x * sun_x + east_y * sun_y + east_z * sun_z
        marker_sy = north_x * sun_x + north_y * sun_y + north_z * sun_z
        marker_depth = toward_x * sun_x + toward_y * sun_y + toward_z * sun_z
        marker_visible = marker_depth > 0.025
        marker_x = (marker_sx + 1.0) * 0.5 * size - 0.5
        marker_y = (1.0 - marker_sy) * 0.5 * size - 0.5
        marker_radius = min(12.0, max(4.0, size * 0.012))
        marker_strength = min(1.0, max(0.0, marker_depth / 0.20))
        edge_px = max(1.1, size * 0.0018)

        for j in prange(size):
            image_y = (j + 0.5) * inv_size * 2.0 - 1.0
            screen_y = -image_y
            for i in range(size):
                screen_x = (i + 0.5) * inv_size * 2.0 - 1.0
                radius2 = screen_x * screen_x + screen_y * screen_y
                if radius2 >= 1.0:
                    continue

                depth = math.sqrt(1.0 - radius2)
                vx = (screen_x * east_x + screen_y * north_x
                      + depth * toward_x)
                vy = (screen_x * east_y + screen_y * north_y
                      + depth * toward_y)
                vz = (screen_x * east_z + screen_y * north_z
                      + depth * toward_z)

                latitude = math.asin(min(1.0, max(-1.0, vz)))
                longitude = math.atan2(vy, vx)

                u = (longitude / (2.0 * math.pi) + 0.5) % 1.0
                fx = u * (width - 1)
                fy = (0.5 - latitude / math.pi) * (height - 1)
                x0 = int(fx)
                y0 = int(fy)
                if x0 < 0:
                    x0 = 0
                elif x0 >= width:
                    x0 = width - 1
                if y0 < 0:
                    y0 = 0
                elif y0 >= height - 1:
                    y0 = height - 2
                x1 = x0 + 1
                if x1 >= width:
                    x1 = 0
                y1 = y0 + 1
                ax = fx - x0
                ay = fy - y0

                # Bilinear sample the two NASA maps.
                dr = (day[y0, x0, 0] * (1.0 - ax)
                      + day[y0, x1, 0] * ax) * (1.0 - ay) \
                    + (day[y1, x0, 0] * (1.0 - ax)
                       + day[y1, x1, 0] * ax) * ay
                dg = (day[y0, x0, 1] * (1.0 - ax)
                      + day[y0, x1, 1] * ax) * (1.0 - ay) \
                    + (day[y1, x0, 1] * (1.0 - ax)
                       + day[y1, x1, 1] * ax) * ay
                db = (day[y0, x0, 2] * (1.0 - ax)
                      + day[y0, x1, 2] * ax) * (1.0 - ay) \
                    + (day[y1, x0, 2] * (1.0 - ax)
                       + day[y1, x1, 2] * ax) * ay
                nr = (night[y0, x0, 0] * (1.0 - ax)
                      + night[y0, x1, 0] * ax) * (1.0 - ay) \
                    + (night[y1, x0, 0] * (1.0 - ax)
                       + night[y1, x1, 0] * ax) * ay
                ng = (night[y0, x0, 1] * (1.0 - ax)
                      + night[y0, x1, 1] * ax) * (1.0 - ay) \
                    + (night[y1, x0, 1] * (1.0 - ax)
                       + night[y1, x1, 1] * ax) * ay
                nb = (night[y0, x0, 2] * (1.0 - ax)
                      + night[y0, x1, 2] * ax) * (1.0 - ay) \
                    + (night[y1, x0, 2] * (1.0 - ax)
                       + night[y1, x1, 2] * ax) * ay

                sun_dot = vx * sun_x + vy * sun_y + vz * sun_z
                lit = (sun_dot + 0.060) / 0.125
                if lit < 0.0:
                    lit = 0.0
                elif lit > 1.0:
                    lit = 1.0
                lit = lit * lit * (3.0 - 2.0 * lit)

                diffuse = 0.0
                if sun_dot > 0.0:
                    diffuse = sun_dot ** 0.30
                day_shade = 0.84 + 0.16 * diffuse
                blue_water = (db - dr - 4.0) / 36.0
                if blue_water < 0.0:
                    blue_water = 0.0
                elif blue_water > 1.0:
                    blue_water = 1.0

                red = min(255.0, max(0.0, (
                    dr * 1.28 + 2.0 + blue_water * 3.0) * day_shade
                )) * lit + min(255.0, max(0.0, nr * 1.05 + 0.8)) * (1.0 - lit)
                green = min(255.0, max(0.0, (
                    dg * 1.28 + 2.0 + blue_water * 14.0) * day_shade
                )) * lit + min(255.0, max(0.0, ng * 1.05 + 2.0)) * (1.0 - lit)
                blue = min(255.0, max(0.0, (
                    db * 1.28 + 2.0 + blue_water * 34.0) * day_shade
                )) * lit + min(255.0, max(0.0, nb * 1.05 + 5.0)) * (1.0 - lit)

                twilight = math.exp(-((sun_dot + 0.005) / 0.070) ** 2)
                red += twilight * 16.0
                green += twilight * 6.88
                blue += twilight * 2.72

                radial = math.sqrt(radius2)
                rim = (radial - 0.948) / 0.052
                if rim < 0.0:
                    rim = 0.0
                elif rim > 1.0:
                    rim = 1.0
                rim = rim ** 1.7
                day_limb = sun_dot * 2.4 + 0.38
                if day_limb < 0.0:
                    day_limb = 0.0
                elif day_limb > 1.0:
                    day_limb = 1.0
                limb_light = rim * (0.22 + 0.78 * day_limb)
                red += limb_light * 58.0
                green += limb_light * 123.0
                blue += limb_light * 196.0

                if marker_visible:
                    dx = i - marker_x
                    dy = j - marker_y
                    distance = math.sqrt(dx * dx + dy * dy)
                    glow = math.exp(
                        -(distance / (marker_radius * 2.5)) ** 2
                    ) * 0.52 * marker_strength
                    ring = math.exp(
                        -((distance - marker_radius * 1.45)
                          / max(0.75, size * 0.0018)) ** 2
                    ) * 0.68 * marker_strength
                    core = (marker_radius * 0.55 - distance) \
                        / max(0.8, marker_radius * 0.45)
                    if core < 0.0:
                        core = 0.0
                    elif core > 1.0:
                        core = 1.0
                    core *= marker_strength
                    gold = glow + ring * 0.9
                    red += gold * 255.0
                    green += gold * 197.0
                    blue += gold * 93.0
                    red += core * (255.0 - red)
                    green += core * (245.0 - green)
                    blue += core * (214.0 - blue)

                out[j, i, 0] = min(255.0, max(0.0, red))
                out[j, i, 1] = min(255.0, max(0.0, green))
                out[j, i, 2] = min(255.0, max(0.0, blue))
                surface_alpha = (1.0 - radial) * (size * 0.5) / edge_px
                if surface_alpha < 0.0:
                    surface_alpha = 0.0
                elif surface_alpha > 1.0:
                    surface_alpha = 1.0
                out[j, i, 3] = surface_alpha * 255.0
else:
    _numba_render_surface = None


# ---------------------------------------------------------------------------
# Globe renderer
# ---------------------------------------------------------------------------
class GlobeRenderer:
    """Samples NASA equirectangular maps onto an orthographic globe."""

    def __init__(self, asset_dir: Path = ASSET_DIR) -> None:
        if np is None or Image is None:
            raise RuntimeError("numpy and Pillow are required")
        self.day = self._load(asset_dir / DAY_TEXTURE.name)
        self.night = self._load(asset_dir / NIGHT_TEXTURE.name)
        if self.day.shape != self.night.shape:
            raise ValueError("day and night textures must have matching sizes")
        if self.day.shape[0] * 2 != self.day.shape[1]:
            raise ValueError("Earth textures must be equirectangular (2:1)")
        self._halo_cache: dict[tuple[int, int], Image.Image] = {}
        self._use_numba = _numba_render_surface is not None

    @property
    def accelerated(self) -> bool:
        """True when the JIT-compiled interactive shader is available."""
        return self._use_numba

    @staticmethod
    def _load(path: Path):
        if not path.exists():
            raise FileNotFoundError(
                f"Earth texture not found:\n{path}\n\n"
                "Re-download the live_earth/assets folder and try again."
            )
        try:
            with Image.open(path) as source:
                rgb = source.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Could not read Earth texture:\n{path}\n\n{exc}")
        array = np.asarray(rgb, dtype=np.float32)
        if array.shape[0] < 128 or array.shape[1] < 256:
            raise ValueError(f"Earth texture is too small: {path}")
        return array

    def _halo(self, size: int, pad: int) -> Image.Image:
        key = (size, pad)
        cached = self._halo_cache.get(key)
        if cached is not None:
            return cached

        side = size + pad * 2
        coords = (np.arange(side, dtype=np.float32) - (side - 1) / 2.0)
        x2, y2 = np.meshgrid(coords, coords)
        distance = np.sqrt(x2 * x2 + y2 * y2)
        radius = size / 2.0
        outward = np.maximum(distance - radius, 0.0) / max(1.0, pad)
        alpha = (np.exp(-(outward / 0.46) ** 2) * 0.15
                 + np.exp(-(outward / 1.35) ** 2) * 0.045)
        alpha *= np.clip((distance - (radius - 1.2)) / 2.4, 0.0, 1.0)
        alpha = np.clip(alpha, 0.0, 1.0)

        rgba = np.zeros((side, side, 4), dtype=np.uint8)
        rgba[..., 0] = 52
        rgba[..., 1] = 128
        rgba[..., 2] = 209
        rgba[..., 3] = (alpha * 255.0).astype(np.uint8)
        image = Image.fromarray(rgba)
        if len(self._halo_cache) >= 4:
            self._halo_cache.pop(next(iter(self._halo_cache)))
        self._halo_cache[key] = image
        return image

    def _sample(self, texture, fx, fy, x0, x1, y0, y1, ax, ay):
        top = (texture[y0, x0] * (1.0 - ax[..., None])
               + texture[y0, x1] * ax[..., None])
        bottom = (texture[y1, x0] * (1.0 - ax[..., None])
                  + texture[y1, x1] * ax[..., None])
        return top * (1.0 - ay[..., None]) + bottom * ay[..., None]

    def render(self, diameter: int, view_lat: float, view_lon: float,
               solar: SolarPosition):
        """Return (RGBA image, outer padding used around the globe)."""
        if np is None or Image is None:
            raise RuntimeError("numpy and Pillow are required")
        if self._use_numba:
            try:
                return self._render_numba(diameter, view_lat, view_lon, solar)
            except Exception:
                # Numba is optional; if its compiled shader cannot run on
                # this machine, keep the app alive with the numpy renderer.
                self._use_numba = False
        return self._render_numpy(diameter, view_lat, view_lon, solar)

    def _render_numba(self, diameter: int, view_lat: float, view_lon: float,
                      solar: SolarPosition):
        size = max(96, int(round(diameter)))
        pad = max(14, int(round(size * 0.045)))
        camera = camera_basis(view_lat, view_lon)
        sun = unit_vector(solar.subsolar_lat, solar.subsolar_lon)
        surface_rgba = np.zeros((size, size, 4), dtype=np.uint8)
        _numba_render_surface(
            surface_rgba, self.day, self.night, size,
            camera.toward[0], camera.toward[1], camera.toward[2],
            camera.east[0], camera.east[1], camera.east[2],
            camera.north[0], camera.north[1], camera.north[2],
            sun[0], sun[1], sun[2],
        )
        surface = Image.fromarray(surface_rgba)
        composite = self._halo(size, pad).copy()
        composite.alpha_composite(surface, (pad, pad))
        return composite, pad

    def _render_numpy(self, diameter: int, view_lat: float, view_lon: float,
                      solar: SolarPosition):
        size = max(96, int(round(diameter)))
        pad = max(14, int(round(size * 0.045)))

        # Pixel centers in the unit disc; screen y points down on the canvas.
        coord = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
        xg = coord[None, :]
        yg = -coord[:, None]
        radius2 = xg * xg + yg * yg
        inside = radius2 < 1.0
        depth_surface = np.sqrt(np.clip(1.0 - radius2, 0.0, 1.0))

        camera = camera_basis(view_lat, view_lon)
        east = np.asarray(camera.east, dtype=np.float32)
        north = np.asarray(camera.north, dtype=np.float32)
        toward = np.asarray(camera.toward, dtype=np.float32)

        # Recover the world-space normal for every pixel.
        nx = xg * east[0] + yg * north[0] + depth_surface * toward[0]
        ny = xg * east[1] + yg * north[1] + depth_surface * toward[1]
        nz = xg * east[2] + yg * north[2] + depth_surface * toward[2]

        latitude = np.arcsin(np.clip(nz, -1.0, 1.0))
        longitude = np.arctan2(ny, nx)

        # Stable bilinear sampling, with longitude wrap and latitude clamp.
        fx = ((longitude / (2.0 * math.pi) + 0.5) % 1.0) * (self.day.shape[1] - 1)
        fy = (0.5 - latitude / math.pi) * (self.day.shape[0] - 1)
        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        x0 = np.clip(x0, 0, self.day.shape[1] - 1)
        y0 = np.clip(y0, 0, self.day.shape[0] - 2)
        x1 = (x0 + 1) % self.day.shape[1]
        y1 = y0 + 1
        ax = np.clip(fx - x0, 0.0, 1.0)
        ay = np.clip(fy - y0, 0.0, 1.0)

        day = self._sample(self.day, fx, fy, x0, x1, y0, y1, ax, ay)
        night = self._sample(self.night, fx, fy, x0, x1, y0, y1, ax, ay)

        sun = np.asarray(unit_vector(solar.subsolar_lat,
                                    solar.subsolar_lon), dtype=np.float32)
        sun_dot = nx * sun[0] + ny * sun[1] + nz * sun[2]

        # Soft terminator centered on the true geometric horizon.  The NASA
        # map has very dark open oceans, so lift the blue-dominant water
        # pixels without bleaching the land.  A touch of diffuse falloff
        # gives the daylit hemisphere some roundness.
        lit = smoothstep(-0.060, 0.065, sun_dot)
        diffuse = np.clip(sun_dot, 0.0, 1.0) ** 0.30
        blue_water = np.clip((day[..., 2] - day[..., 0] - 4.0) / 36.0,
                             0.0, 1.0)
        day_rgb = day * 1.28 + 2.0
        day_rgb += blue_water[..., None] * np.array(
            [3.0, 14.0, 34.0], dtype=np.float32
        )
        day_rgb = np.clip(day_rgb * (0.86 + 0.14 * diffuse)[..., None],
                          0.0, 255.0)
        night_rgb = np.clip(night * 1.05
                            + np.array([0.8, 2.0, 5.0], dtype=np.float32),
                            0.0, 255.0)

        color = day_rgb * lit[..., None] + night_rgb * (1.0 - lit[..., None])

        # A restrained warm seam at the twilight belt.
        twilight = np.exp(-((sun_dot + 0.005) / 0.070) ** 2)
        color += (twilight * 16.0)[..., None] * np.array(
            [1.0, 0.43, 0.17], dtype=np.float32
        )

        # Air glow near the limb, stronger on the daylit side.
        radial = np.sqrt(np.clip(radius2, 0.0, 1.0))
        rim = np.clip((radial - 0.948) / 0.052, 0.0, 1.0) ** 1.7
        day_limb = np.clip(sun_dot * 2.4 + 0.38, 0.0, 1.0)
        color += (rim * (0.22 + 0.78 * day_limb))[..., None] * np.array(
            [58.0, 123.0, 196.0], dtype=np.float32
        )

        marker_x = marker_y = None
        sun_x, sun_y, sun_depth = project_vector(
            unit_vector(solar.subsolar_lat, solar.subsolar_lon), camera
        )
        if sun_depth > 0.025:
            marker_x = ((sun_x + 1.0) * 0.5 * size - 0.5)
            marker_y = ((1.0 - sun_y) * 0.5 * size - 0.5)
            xs = np.arange(size, dtype=np.float32)[None, :]
            ys = np.arange(size, dtype=np.float32)[:, None]
            distance = np.sqrt((xs - marker_x) ** 2 + (ys - marker_y) ** 2)
            radius = clamp(size * 0.012, 4.0, 12.0)
            glow = np.exp(-(distance / (radius * 2.5)) ** 2) * 0.52
            ring = np.exp(-((distance - radius * 1.45)
                            / max(0.75, size * 0.0018)) ** 2) * 0.68
            core = np.clip((radius * 0.55 - distance) / max(0.8, radius * 0.45),
                           0.0, 1.0)
            gold = np.array([255.0, 197.0, 93.0], dtype=np.float32)
            warm_white = np.array([255.0, 245.0, 214.0], dtype=np.float32)
            alpha_marker = clamp(sun_depth / 0.20, 0.0, 1.0)
            color += (glow * alpha_marker)[..., None] * gold
            color += (ring * alpha_marker)[..., None] * gold * 0.9
            color += ((core * alpha_marker)[..., None]
                      * (warm_white - color)).clip(-255.0, 255.0)

        color = np.clip(color, 0.0, 255.0)

        edge_px = max(1.1, size * 0.0018)
        surface_alpha = np.clip((1.0 - radial) * (size / 2.0) / edge_px,
                                0.0, 1.0)
        surface_alpha[~inside] = 0.0

        surface_rgba = np.zeros((size, size, 4), dtype=np.uint8)
        surface_rgba[..., :3] = color.astype(np.uint8)
        surface_rgba[..., 3] = (surface_alpha * 255.0).astype(np.uint8)
        surface = Image.fromarray(surface_rgba)

        composite = self._halo(size, pad).copy()
        composite.alpha_composite(surface, (pad, pad))
        return composite, pad


# ---------------------------------------------------------------------------
# Tkinter application
# ---------------------------------------------------------------------------
class LiveEarthApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self._closing = False
        self._now_utc = utc_now()
        self._solar = solar_position(self._now_utc)
        self.follow_sun = True
        self._view_lat, self._view_lon = follow_view(self._solar)
        self._view_lat = clamp(self._view_lat, -85.0, 85.0)

        self._renderer: GlobeRenderer | None = None
        self._background: Image.Image | None = None
        self._globe_image: Image.Image | None = None
        self._globe_origin: tuple[int, int] = (0, 0)
        self._frame_photo: ImageTk.PhotoImage | None = None
        self._globe_photo: ImageTk.PhotoImage | None = None
        self._last_render_request_mono = 0.0
        self._render_job: str | None = None
        self._resize_job: str | None = None
        self._tick_job: str | None = None
        self._render_error_reported = False
        self._layout_seq = 0
        self._render_generation = 0
        self._applied_generation = -1
        self._want_quick = False
        self._render_queue: queue.Queue = queue.Queue()
        self._render_results: queue.Queue = queue.Queue()
        self._worker_stop = threading.Event()
        self._render_thread: threading.Thread | None = None
        self._poll_job: str | None = None

        self._display_view = (self._view_lat, self._view_lon)
        self._display_solar = self._solar
        self._dragging = False
        self._drag_candidate = False
        self._drag_origin: tuple[float, float] | None = None
        self._drag_view: tuple[float, float] | None = None
        self._hover: tuple[float, float, float, float] | None = None
        self._mouse_xy: tuple[int, int] | None = None
        self._cursor = ""

        self._ids: dict[str, int] = {}
        self._dims = (0, 0)
        self._margin = 48
        self._rail_left = 0
        self._rail_right = 0
        self._rail_top = 0
        self._globe_cx = 0
        self._globe_cy = 0
        self._globe_radius = 0
        self._diameter = 0
        self._footer_y = 0
        self._ui_scale = 1.0
        self._sun_callout_hidden = True

        self.title(WINDOW_TITLE)
        self.configure(bg=SPACE)
        self.minsize(MIN_WIDTH, MIN_HEIGHT)
        self.geometry("1440x900")

        self._maximize()
        try:
            self.tk.call("tk", "scaling", self.winfo_fpixels("1i") / 72.0)
        except Exception:
            pass

        self._build_fonts()
        self.canvas = tk.Canvas(self, bg=SPACE, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        self._bind_events()
        self.update_idletasks()
        self._dark_title_bar()
        self._ui_scale = clamp(self.winfo_fpixels("1i") / 96.0, 0.8, 3.0)

        try:
            self._renderer = GlobeRenderer(ASSET_DIR)
        except Exception as exc:
            self._report_fatal("Could not load the Earth imagery", exc)

        if self._renderer is not None:
            self._render_thread = threading.Thread(
                target=self._render_worker,
                name="live-earth-render",
                daemon=True,
            )
            self._render_thread.start()
            self._poll_job = self.after(12, self._poll_render_results)
        else:
            self.after(0, self._on_close)
            return

        self._resize_job = self.after(35, self._apply_layout)
        self._tick_job = self.after(1000, self._tick)
        self.after(80, self.canvas.focus_set)

    # ---------------- window chrome / fonts ----------------
    def _maximize(self) -> None:
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                self.geometry(
                    f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0"
                )

    def _dark_title_bar(self) -> None:
        if os.name != "nt":
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            enabled = ctypes.c_int(1)
            for attribute in (20, 19):
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attribute, ctypes.byref(enabled),
                    ctypes.sizeof(enabled)
                )
        except Exception:
            pass

    def _build_fonts(self) -> None:
        self.f_title = tkfont.Font(family=FONT_SEMI, size=20)
        self.f_subtitle = tkfont.Font(family=FONT_SEMI, size=8)
        self.f_clock = tkfont.Font(family=FONT_LIGHT, size=29)
        self.f_date = tkfont.Font(family=FONT_SANS, size=10)
        self.f_utc = tkfont.Font(family=FONT_MONO, size=9)
        self.f_caption = tkfont.Font(family=FONT_SEMI, size=8)
        self.f_coord = tkfont.Font(family=FONT_SEMI, size=23)
        self.f_note = tkfont.Font(family=FONT_SEMI, size=8)
        self.f_body = tkfont.Font(family=FONT_SANS, size=10)
        self.f_body_semibold = tkfont.Font(family=FONT_SEMI, size=10)
        self.f_value = tkfont.Font(family=FONT_SANS, size=10)
        self.f_value_mono = tkfont.Font(family=FONT_MONO, size=10)
        self.f_hint = tkfont.Font(family=FONT_SANS, size=8)
        self.f_credit = tkfont.Font(family=FONT_SANS, size=7)
        self.f_marker = tkfont.Font(family=FONT_SEMI, size=9)

    def _px(self, value: float) -> int:
        return int(round(value * self._ui_scale))

    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", self._on_leave)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)
        self.bind("<KeyPress-s>", self._on_sun_view)
        self.bind("<KeyPress-S>", self._on_sun_view)
        self.bind("<Left>", lambda _e: self._nudge_view(-5.0, 0.0))
        self.bind("<Right>", lambda _e: self._nudge_view(5.0, 0.0))
        self.bind("<Up>", lambda _e: self._nudge_view(0.0, 5.0))
        self.bind("<Down>", lambda _e: self._nudge_view(0.0, -5.0))
        self.bind("<F11>", self._toggle_fullscreen)
        self.bind("<Escape>", self._on_escape)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- sizing / layout ----------------
    def _on_configure(self, event) -> None:
        if event.widget is not self.canvas:
            return
        if (event.width, event.height) == self._dims:
            return
        self._dims = (event.width, event.height)
        if self._closing:
            return
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.after(90, self._apply_layout)

    def _apply_layout(self) -> None:
        self._resize_job = None
        if self._closing:
            return
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        if width < 100 or height < 100:
            self._resize_job = self.after(40, self._apply_layout)
            return

        self._dims = (width, height)
        self._layout_seq += 1
        self._ui_scale = clamp(self.winfo_fpixels("1i") / 96.0, 0.8, 3.0)
        m = self._px(48)
        self._margin = m
        rail_w = int(clamp(width * 0.255, self._px(300), self._px(390)))
        self._rail_right = width - m
        self._rail_left = self._rail_right - rail_w
        self._rail_top = max(self._px(178), int(height * 0.263))

        globe_left = m
        globe_right = self._rail_left - self._px(68)
        globe_top = self._px(76)
        globe_bottom = height - self._px(78)
        available_w = max(200, globe_right - globe_left)
        available_h = max(200, globe_bottom - globe_top)
        diameter = int(min(available_w * 0.97, available_h * 1.00, 1320))
        self._diameter = max(180, diameter)
        self._globe_radius = self._diameter / 2.0
        self._globe_cx = globe_left + available_w / 2.0
        self._globe_cy = globe_top + available_h / 2.0
        self._footer_y = height - self._px(36)

        self._background = self._make_background(
            width, height, self._globe_cx, self._globe_cy, self._diameter
        )
        self._rebuild_canvas()
        self._request_render(0, quick=False)

    def _make_background(self, width: int, height: int, cx: float, cy: float,
                         diameter: int):
        if np is None or Image is None:
            raise RuntimeError("numpy and Pillow are required")

        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
        yy = ys[:, None]
        xx = xs[None, :]

        base = np.empty((height, width, 3), dtype=np.float32)
        base[..., 0] = 1.7 + 3.7 * yy + 1.1 * xx
        base[..., 1] = 3.4 + 6.4 * yy + 1.8 * xx
        base[..., 2] = 7.0 + 12.0 * yy + 3.0 * xx

        # A quiet blue glow beneath the globe.
        gx = (np.arange(width, dtype=np.float32)[None, :] - cx) / max(diameter, 1)
        gy = (np.arange(height, dtype=np.float32)[:, None] - cy) / max(diameter, 1)
        glow = np.exp(-(gx * gx + gy * gy) * 2.6)
        base += glow[..., None] * np.array([4.2, 11.0, 20.0], dtype=np.float32)

        # A faint diagonal haze, like a very understated Milky Way.
        haze = np.exp(-(((xx * 0.62 + yy * 0.28) - 0.44) / 0.25) ** 2)
        base += (haze * 0.55)[..., None] * np.array(
            [3.0, 4.8, 8.0], dtype=np.float32
        )

        image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        rng = random.Random(0x1EAF2026)
        count = int(clamp(width * height / 4700, 150, 480))
        for _ in range(count):
            x = rng.randrange(width)
            y = rng.randrange(height)
            tier = rng.random()
            if tier < 0.73:
                bright = rng.randint(28, 88)
                size = 0
                color = (bright, bright + rng.randint(0, 8),
                         min(255, bright + rng.randint(6, 18)))
            elif tier < 0.95:
                bright = rng.randint(90, 160)
                size = 1
                color = (bright, bright + 3, min(255, bright + 10))
            else:
                bright = rng.randint(165, 235)
                size = 1
                color = (bright, bright, min(255, bright + 5))
                arm = rng.choice((1, 2))
                draw.line((x - 2 - arm, y, x + 2 + arm, y),
                          fill=(bright // 4, bright // 4 + 2, bright // 3))
                draw.line((x, y - 2 - arm, x, y + 2 + arm),
                          fill=(bright // 4, bright // 4 + 2, bright // 3))
            draw.point((x, y), fill=color)
            if size:
                draw.point((x + 1, y), fill=tuple(v // 2 for v in color))
                draw.point((x, y + 1), fill=tuple(v // 2 for v in color))

        array = np.asarray(image, dtype=np.float32)
        fade = smoothstep(0.63, 0.96, xs)[None, :]
        target = np.array([2.0, 5.5, 10.5], dtype=np.float32)
        array = (array * (1.0 - 0.60 * fade[..., None])
                 + target * (0.60 * fade[..., None]))

        nx = xs * 2.0 - 1.0
        ny = ys * 2.0 - 1.0
        vignette = 1.0 - 0.17 * np.clip(
            0.55 * nx[None, :] ** 2 + 0.55 * ny[:, None] ** 2, 0.0, 1.0
        )
        array *= vignette[..., None]
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    # ---------------- canvas drawing ----------------
    def _text(self, name: str | None, x: float, y: float, text: str,
              font, fill: str, anchor: str = "nw", **kwargs) -> int:
        item = self.canvas.create_text(
            x, y, text=text, font=font, fill=fill, anchor=anchor, **kwargs
        )
        if name:
            self._ids[name] = item
        return item

    def _line(self, name: str | None, *coords, fill=LINE, width=1, **kwargs) -> int:
        item = self.canvas.create_line(
            *coords, fill=fill, width=width, **kwargs
        )
        if name:
            self._ids[name] = item
        return item

    def _rebuild_canvas(self) -> None:
        if self._background is None:
            return
        self._globe_image = None
        self.canvas.delete("all")
        self._ids.clear()
        self._frame_photo = ImageTk.PhotoImage(self._background)
        self._ids["frame"] = self.canvas.create_image(
            0, 0, image=self._frame_photo, anchor="nw"
        )
        self._globe_photo = ImageTk.PhotoImage(
            Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        )
        self._ids["globe"] = self.canvas.create_image(
            0, 0, image=self._globe_photo, anchor="nw", state="hidden"
        )

        margin = self._margin
        width, height = self._dims
        cx, cy = self._globe_cx, self._globe_cy
        radius = self._globe_radius

        # A quiet orbit guide, with four ticks.
        ring = radius + self._px(18)
        self.canvas.create_oval(
            cx - ring, cy - ring, cx + ring, cy + ring,
            outline=ORBIT, width=max(1, self._px(1)), dash=(2, 8)
        )
        for angle in range(0, 360, 90):
            radians = math.radians(angle)
            x1 = cx + math.cos(radians) * (ring - self._px(4))
            y1 = cy + math.sin(radians) * (ring - self._px(4))
            x2 = cx + math.cos(radians) * (ring + self._px(4))
            y2 = cy + math.sin(radians) * (ring + self._px(4))
            self.canvas.create_line(x1, y1, x2, y2, fill="#193044",
                                    width=max(1, self._px(1)))

        self._draw_header(width, margin)
        self._draw_rail()
        self._draw_footer(width, height, margin)
        self._create_callout()
        self._create_pointer_marker()
        self._update_hud()

        self._ids["loading"] = self.canvas.create_text(
            cx, cy, text=tracked("CALCULATING SUNLIGHT"),
            font=self.f_caption, fill=GOLD, anchor="center"
        )

        if self._sun_callout_hidden:
            for key in ("sun_plate", "sun_tag", "sun_shadow", "sun_leader"):
                self.canvas.itemconfigure(self._ids[key], state="hidden")
        else:
            self._update_sun_callout()

    def _draw_header(self, width: int, margin: int) -> None:
        bar_y = margin - self._px(16)
        self.canvas.create_rectangle(
            margin, bar_y, margin + self._px(5), bar_y + self._px(31),
            fill=GOLD, outline=""
        )
        self._text("title", margin + self._px(22), margin - self._px(19),
                   "LIVE EARTH", self.f_title, TEXT)
        self._text("subtitle", margin + self._px(23), margin + self._px(19),
                   tracked("REAL-TIME SOLAR ILLUMINATION"),
                   self.f_subtitle, FAINT)

        self._text("clock", width - margin, margin - self._px(20),
                   "--:--:--", self.f_clock, TEXT, anchor="ne")
        self._text("date", width - margin, margin + self._px(31),
                   "", self.f_date, MUTED, anchor="ne")
        self._text("utc", width - margin, margin + self._px(52),
                   "", self.f_utc, FAINT, anchor="ne")

    def _draw_rail(self) -> None:
        left = self._rail_left
        right = self._rail_right
        top = self._rail_top

        self._line("rail_top_rule", left, top - self._px(22), right,
                   top - self._px(22), fill=LINE)
        self._text("sun_caption", left, top,
                   tracked("SUBSOLAR POINT"), self.f_caption, GOLD)
        self._text("sun_lat", left, top + self._px(27), "", self.f_coord, TEXT)
        self._text("sun_lon", left, top + self._px(63), "", self.f_coord, TEXT)
        self._text("sun_note", left, top + self._px(108),
                   tracked("THE SUN IS DIRECTLY OVERHEAD HERE"),
                   self.f_note, FAINT)

        rule1 = top + self._px(140)
        self._line("rail_rule1", left, rule1, right, rule1, fill=LINE)
        row_y = rule1 + self._px(20)
        for name, label in (
            ("decl", "SOLAR DECLINATION"),
            ("eot", "EQUATION OF TIME"),
            ("view", "VIEW"),
        ):
            self._text(name + "_label", left, row_y, tracked(label),
                       self.f_caption, FAINT)
            self._text(name + "_value", right, row_y, "", self.f_value,
                       TEXT_SOFT, anchor="ne")
            row_y += self._px(35)

        rule2 = row_y + self._px(6)
        self._line("rail_rule2", left, rule2, right, rule2, fill=LINE)
        pointer_y = rule2 + self._px(19)
        self._text("pointer_caption", left, pointer_y,
                   tracked("POINTER"), self.f_caption, GOLD)
        self._text("pointer_coord", left, pointer_y + self._px(25),
                   "", self.f_body_semibold, TEXT)
        self._text("pointer_info", left, pointer_y + self._px(48),
                   "", self.f_value_mono, MUTED)
        self._text("pointer_hint1", left, pointer_y + self._px(27),
                   "MOVE OVER THE GLOBE", self.f_note, FAINT)
        self._text("pointer_hint2", left, pointer_y + self._px(45),
                   "to sample the Sun at any location.", self.f_body, FAINT)

    def _draw_footer(self, width: int, height: int, margin: int) -> None:
        y = height - self._px(34)
        self._line("footer_rule", margin, y - self._px(22),
                   self._rail_right, y - self._px(22), fill=LINE)
        hint = ("DRAG TO SPIN   \N{MIDDLE DOT}   HOVER TO SAMPLE   "
                "\N{MIDDLE DOT}   S / DOUBLE-CLICK  SUN VIEW   "
                "\N{MIDDLE DOT}   F11  FULLSCREEN   "
                "\N{MIDDLE DOT}   ESC  EXIT")
        credit = ("NOAA SOLAR MODEL   \N{MIDDLE DOT}   "
                  "NASA EARTH OBSERVATORY")
        self._text("footer_hint", margin, y, hint, self.f_hint, FAINT)
        available = self._rail_right - margin
        if (self.f_hint.measure(hint) + self.f_credit.measure(credit)
                + self._px(30) > available):
            # Tuck the credit above the rule on very narrow windows.
            credit_y = y - self._px(30)
        else:
            credit_y = y
        self._text("credit", self._rail_right, credit_y, credit,
                   self.f_credit, "#425a6e", anchor="ne")

    def _create_callout(self) -> None:
        self._ids["sun_plate"] = self.canvas.create_rectangle(
            0, 0, 1, 1, fill="#07111b", outline="#5b4a24",
            width=max(1, self._px(1))
        )
        self._ids["sun_leader"] = self.canvas.create_line(
            0, 0, 1, 1, fill=GOLD, width=max(1, self._px(1)), dash=(2, 3)
        )
        self._ids["sun_shadow"] = self.canvas.create_text(
            0, 0, text="SUN OVERHEAD", font=self.f_marker, fill=SPACE,
            anchor="sw"
        )
        self._ids["sun_tag"] = self.canvas.create_text(
            0, 0, text="SUN OVERHEAD", font=self.f_marker, fill=GOLD_SOFT,
            anchor="sw"
        )
        for key in ("sun_plate", "sun_shadow", "sun_tag", "sun_leader"):
            self.canvas.itemconfigure(self._ids[key], state="hidden")

    def _create_pointer_marker(self) -> None:
        self._ids["pointer_ring"] = self.canvas.create_oval(
            0, 0, 1, 1, outline=TEXT_SOFT, width=max(1, self._px(1)),
            state="hidden"
        )
        self._ids["pointer_dot"] = self.canvas.create_oval(
            0, 0, 1, 1, fill=GOLD, outline="", state="hidden"
        )

    def _paint_globe_layer(self) -> None:
        """Update only the globe's box instead of rebuilding the whole frame."""
        if (self._background is None or self._globe_image is None
                or "globe" not in self._ids):
            return
        left, top = self._globe_origin
        side = self._globe_image.width
        box = (left, top, left + side, top + side)
        background = self._background.crop(box)
        background.paste(self._globe_image, (0, 0), self._globe_image)
        self._globe_photo = ImageTk.PhotoImage(background)
        self.canvas.coords(self._ids["globe"], left, top)
        self.canvas.itemconfigure(
            self._ids["globe"], image=self._globe_photo, state="normal"
        )
        if "loading" in self._ids:
            self.canvas.itemconfigure(self._ids["loading"], state="hidden")

    # ---------------- dynamic text ----------------
    def _update_hud(self) -> None:
        if not self._ids or self._closing:
            return
        local = self._now_utc.astimezone()
        self.canvas.itemconfigure(self._ids["clock"],
                                  text=local.strftime("%H:%M:%S"))
        zone = local.tzname() or "LOCAL TIME"
        self.canvas.itemconfigure(
            self._ids["date"],
            text=f"{local_date_text(local)}   \N{MIDDLE DOT}   {zone.upper()}"
        )
        self.canvas.itemconfigure(
            self._ids["utc"],
            text=f"UTC {self._now_utc.strftime('%H:%M:%S')}   "
                 f"\N{MIDDLE DOT}   LOCAL {format_offset(local)}"
        )
        self.canvas.itemconfigure(self._ids["sun_lat"],
                                  text=format_lat(self._solar.subsolar_lat))
        self.canvas.itemconfigure(self._ids["sun_lon"],
                                  text=format_lon(self._solar.subsolar_lon))
        self.canvas.itemconfigure(
            self._ids["decl_value"],
            text=f"{self._solar.declination:+.2f}\N{DEGREE SIGN}"
        )
        self.canvas.itemconfigure(
            self._ids["eot_value"],
            text=f"{self._solar.equation_of_time_min:+.1f} min"
        )
        self.canvas.itemconfigure(
            self._ids["view_value"],
            text="SUN-FOLLOW" if self.follow_sun else "FREE VIEW"
        )
        self._update_pointer_readout()

    def _update_pointer_readout(self) -> None:
        if not self._ids:
            return
        active = self._hover is not None
        if active:
            lat, lon, altitude, _ = self._hover  # type: ignore[misc]
            self.canvas.itemconfigure(
                self._ids["pointer_coord"],
                text=f"{format_lat(lat)}   \N{MIDDLE DOT}   {format_lon(lon)}"
            )
            self.canvas.itemconfigure(
                self._ids["pointer_info"],
                text=f"SUN ALT {altitude:+6.1f}\N{DEGREE SIGN}   "
                     f"\N{MIDDLE DOT}   {light_phase(altitude)}"
            )
            for key in ("pointer_hint1", "pointer_hint2"):
                self.canvas.itemconfigure(self._ids[key], state="hidden")
            for key in ("pointer_coord", "pointer_info"):
                self.canvas.itemconfigure(self._ids[key], state="normal")
        else:
            for key in ("pointer_coord", "pointer_info"):
                self.canvas.itemconfigure(self._ids[key], state="hidden")
            for key in ("pointer_hint1", "pointer_hint2"):
                self.canvas.itemconfigure(self._ids[key], state="normal")

    def _update_sun_callout(self) -> None:
        if not self._ids or self._globe_image is None:
            return
        view_lat, view_lon = self._display_view
        sx, sy, depth = sun_screen_position(
            view_lat, view_lon, self._display_solar
        )
        visible = depth > 0.025
        self._sun_callout_hidden = not visible
        keys = ("sun_plate", "sun_shadow", "sun_tag", "sun_leader")
        if not visible:
            for key in keys:
                self.canvas.itemconfigure(self._ids[key], state="hidden")
            return

        radius = self._globe_radius
        cx, cy = self._globe_cx, self._globe_cy
        mx = cx + sx * radius
        my = cy - sy * radius
        label = "SUN OVERHEAD"
        text_width = self.f_marker.measure(label)
        gap = self._px(13)
        label_x = mx + gap
        label_y = my - gap
        label_x = clamp(label_x, self._margin + self._px(4),
                        self._rail_left - text_width - self._px(24))
        label_y = clamp(label_y, self._px(92),
                        self._dims[1] - self._px(64))
        anchor = "sw"
        if label_x < mx:
            anchor = "se"
        pad_x = self._px(6)
        pad_y = self._px(3)
        line_height = self.f_marker.metrics("linespace")
        if anchor == "sw":
            plate = (label_x - pad_x, label_y - line_height - pad_y,
                     label_x + text_width + pad_x, label_y + pad_y)
            line_end_x = plate[0]
        else:
            plate = (label_x - text_width - pad_x, label_y - line_height - pad_y,
                     label_x + pad_x, label_y + pad_y)
            line_end_x = plate[2]
        line_end_y = label_y

        self.canvas.coords(self._ids["sun_plate"], *plate)
        self.canvas.itemconfigure(self._ids["sun_plate"], state="normal")
        for key in ("sun_shadow", "sun_tag"):
            self.canvas.coords(self._ids[key], label_x, label_y)
            self.canvas.itemconfigure(self._ids[key], state="normal",
                                      anchor=anchor)
        self.canvas.itemconfigure(self._ids["sun_shadow"], text=label,
                                  fill="#081018")
        self.canvas.itemconfigure(self._ids["sun_tag"], text=label)
        self.canvas.coords(self._ids["sun_leader"], mx, my,
                           line_end_x, line_end_y)
        self.canvas.itemconfigure(self._ids["sun_leader"], state="normal")

    def _set_cursor(self, cursor: str) -> None:
        if cursor != self._cursor:
            self._cursor = cursor
            try:
                self.canvas.configure(cursor=cursor)
            except tk.TclError:
                pass

    # ---------------- clock, render scheduling ----------------
    def _tick(self) -> None:
        if self._closing:
            return
        self._now_utc = utc_now()
        self._solar = solar_position(self._now_utc)
        self._update_hud()
        if (not self._dragging
                and self._diameter > 0
                and time.monotonic() - self._last_render_request_mono
                >= IDLE_RENDER_SECONDS):
            self._request_render(0, quick=False)
        self._tick_job = self.after(1000, self._tick)

    def _request_render(self, delay_ms: int = 0,
                        quick: bool | None = None) -> None:
        """Coalesce a render request; the actual render runs in a worker."""
        if self._closing or self._renderer is None:
            return
        if quick is not None:
            self._want_quick = quick
        if self._render_job is not None:
            if not quick and delay_ms <= 0:
                try:
                    self.after_cancel(self._render_job)
                except Exception:
                    pass
                self._render_job = None
            else:
                return
        self._render_job = self.after(max(0, delay_ms),
                                      self._dispatch_render)

    def _dispatch_render(self) -> None:
        self._render_job = None
        if self._closing or self._renderer is None or self._diameter <= 0:
            return
        if self.follow_sun:
            self._view_lat, self._view_lon = follow_view(self._solar)
        display = max(96, int(self._diameter))
        if self._renderer.accelerated:
            target = display
        elif self._want_quick:
            # Without Numba, keep interaction cheap and let the post-release
            # render restore full detail.
            target = max(200, min(display, int(display * 0.36)))
        else:
            target = display
        self._render_generation += 1
        request = (
            self._render_generation,
            self._layout_seq,
            display,
            target,
            self._view_lat,
            self._view_lon,
            self._solar,
        )
        self._last_render_request_mono = time.monotonic()
        self._render_queue.put(request)

    def _render_worker(self) -> None:
        """Render off the Tk thread; only the newest queued frame survives."""
        renderer = self._renderer
        while not self._worker_stop.is_set():
            try:
                request = self._render_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if request is None:
                return
            while True:
                try:
                    newer = self._render_queue.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    return
                request = newer

            (generation, layout_seq, display, target,
             view_lat, view_lon, solar) = request
            try:
                image, pad = renderer.render(
                    target, view_lat, view_lon, solar
                )
                if target != display:
                    scale = display / target
                    side = max(2, int(round(image.width * scale)))
                    image = image.resize(
                        (side, side), Image.Resampling.BILINEAR
                    )
                    pad = int(round(pad * scale))
                result = (generation, layout_seq, image, pad, None,
                          view_lat, view_lon, solar)
            except Exception as exc:  # reported on the UI thread
                result = (generation, layout_seq, None, 0, exc,
                          view_lat, view_lon, solar)
            self._render_results.put(result)

    def _poll_render_results(self) -> None:
        if self._closing:
            return
        newest = None
        while True:
            try:
                newest = self._render_results.get_nowait()
            except queue.Empty:
                break
        if newest is not None:
            (generation, layout_seq, image, pad, error,
             view_lat, view_lon, solar) = newest
            if layout_seq == self._layout_seq and generation > self._applied_generation:
                if error is not None:
                    self._handle_render_error(error)
                elif image is not None:
                    self._applied_generation = generation
                    self._display_view = (view_lat, view_lon)
                    self._display_solar = solar
                    self._globe_image = image
                    self._globe_origin = (
                        int(round(self._globe_cx - image.width / 2.0)),
                        int(round(self._globe_cy - image.height / 2.0)),
                    )
                    self._paint_globe_layer()
                    self._update_sun_callout()
                    if self._mouse_xy is not None and not self._dragging:
                        self._refresh_hover(*self._mouse_xy)
        self._poll_job = self.after(12, self._poll_render_results)

    def _handle_render_error(self, exc: BaseException) -> None:
        report = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        try:
            ERROR_LOG.write_text(report, encoding="utf-8")
        except OSError:
            pass
        if self._render_error_reported:
            return
        self._render_error_reported = True
        try:
            messagebox.showerror(
                "Live Earth - render error",
                f"Could not render the globe.\n\n{exc}\n\n"
                f"Details were written to:\n{ERROR_LOG}"
            )
        except Exception:
            print(report, file=sys.stderr)

    # ---------------- mouse interaction ----------------
    def _event_on_globe(self, x: float, y: float):
        if self._globe_radius <= 0:
            return None
        ux = (x - self._globe_cx) / self._globe_radius
        uy = (self._globe_cy - y) / self._globe_radius
        if ux * ux + uy * uy > 1.0:
            return None
        return ux, uy

    def _hide_hover_marker(self) -> None:
        self._hover = None
        if not self._ids:
            return
        for key in ("pointer_ring", "pointer_dot"):
            if key in self._ids:
                self.canvas.itemconfigure(self._ids[key], state="hidden")

    def _refresh_hover(self, x: float, y: float) -> None:
        point = self._event_on_globe(x, y)
        if point is None or self._globe_image is None:
            self._hide_hover_marker()
            self._update_pointer_readout()
            return

        view_lat, view_lon = self._display_view
        lat, lon, depth = unproject_point(
            point[0], point[1], camera_basis(view_lat, view_lon)
        )
        altitude = solar_elevation(lat, lon, self._display_solar)
        self._hover = (lat, lon, altitude, depth)
        ring = max(5, self._px(6))
        ring_id = self._ids.get("pointer_ring")
        dot_id = self._ids.get("pointer_dot")
        if ring_id is not None:
            self.canvas.coords(ring_id, x - ring, y - ring,
                               x + ring, y + ring)
            self.canvas.itemconfigure(ring_id, state="normal")
        if dot_id is not None:
            self.canvas.coords(dot_id, x - 1, y - 1, x + 2, y + 2)
            self.canvas.itemconfigure(dot_id, state="normal")
        self._update_pointer_readout()

    def _on_motion(self, event) -> None:
        if self._closing:
            return
        if self._dragging:
            return
        self._mouse_xy = (event.x, event.y)
        point = self._event_on_globe(event.x, event.y)
        if point is None or self._globe_image is None:
            self._set_cursor("")
            self._hide_hover_marker()
            self._update_pointer_readout()
            return

        self._set_cursor("hand2")
        self._refresh_hover(event.x, event.y)

    def _on_leave(self, _event=None) -> None:
        self._mouse_xy = None
        if not self._dragging:
            self._set_cursor("")
            self._hide_hover_marker()
            self._update_pointer_readout()

    def _on_press(self, event) -> None:
        self._mouse_xy = (event.x, event.y)
        if self._globe_image is None:
            return
        point = self._event_on_globe(event.x, event.y)
        if point is None:
            return
        self._drag_candidate = True
        self._dragging = False
        self._drag_origin = (event.x, event.y)
        self._drag_view = (self._view_lat, self._view_lon)
        self._set_cursor("fleur")
        self._hide_hover_marker()

    def _on_drag(self, event) -> None:
        if not self._drag_candidate or self._drag_view is None:
            return
        self._mouse_xy = (event.x, event.y)
        if self._drag_origin is None:
            return
        dx = event.x - self._drag_origin[0]
        dy = event.y - self._drag_origin[1]
        if not self._dragging and abs(dx) + abs(dy) < 4:
            return
        if not self._dragging:
            self._dragging = True
            if self.follow_sun:
                self.follow_sun = False
                self._update_hud()
        scale = 180.0 / math.pi / max(1.0, self._globe_radius)
        self._view_lon = normalize_longitude(self._drag_view[1] - dx * scale)
        self._view_lat = clamp(self._drag_view[0] + dy * scale, -85.0, 85.0)
        self._request_render(8, quick=True)

    def _on_release(self, event) -> None:
        was_dragging = self._dragging
        self._drag_candidate = False
        self._dragging = False
        self._mouse_xy = (event.x, event.y)
        if was_dragging:
            self._request_render(0, quick=False)
        self._set_cursor("hand2" if self._event_on_globe(event.x, event.y)
                         else "")
        if not was_dragging:
            self._on_motion(event)

    def _on_double_click(self, _event=None) -> None:
        self._activate_sun_view()

    def _on_sun_view(self, _event=None) -> None:
        self._activate_sun_view()

    def _activate_sun_view(self) -> None:
        self.follow_sun = True
        self._drag_candidate = False
        self._dragging = False
        self._view_lat, self._view_lon = follow_view(self._solar)
        self._update_hud()
        self._request_render(0, quick=False)

    def _nudge_view(self, delta_lon: float, delta_lat: float) -> None:
        if self._closing:
            return
        self.follow_sun = False
        self._view_lon = normalize_longitude(self._view_lon + delta_lon)
        self._view_lat = clamp(self._view_lat + delta_lat, -85.0, 85.0)
        self._update_hud()
        self._request_render(0, quick=False)

    # ---------------- window commands ----------------
    def _toggle_fullscreen(self, _event=None) -> None:
        try:
            self.attributes("-fullscreen", not self.attributes("-fullscreen"))
        except tk.TclError:
            pass

    def _on_escape(self, _event=None) -> None:
        try:
            if self.attributes("-fullscreen"):
                self.attributes("-fullscreen", False)
                return
        except tk.TclError:
            pass
        self._on_close()

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        for job in (self._tick_job, self._render_job, self._resize_job,
                    self._poll_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        self._worker_stop.set()
        try:
            self._render_queue.put_nowait(None)
        except Exception:
            pass
        self.destroy()

    def _report_fatal(self, message: str, exc: BaseException) -> None:
        report = f"{message}\n{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        print(report, file=sys.stderr)
        try:
            ERROR_LOG.write_text(report, encoding="utf-8")
        except OSError:
            pass
        try:
            messagebox.showerror(
                APP_NAME, f"{message}\n\n{exc}\n\nDetails: {ERROR_LOG}"
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point / dependency handling
# ---------------------------------------------------------------------------
def _enable_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _show_dependency_error(exc: BaseException) -> None:
    message = (
        "Live Earth needs Python 3, Tkinter, numpy, and Pillow.\n\n"
        "Open a terminal in this folder and run:\n"
        "    python -m pip install -r requirements.txt\n\n"
        f"Details: {exc}"
    )
    print(message, file=sys.stderr)
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Live Earth - missing dependency", message)
        root.destroy()
    except Exception:
        pass


def main() -> int:
    _enable_dpi_awareness()
    if _IMPORT_ERROR is not None:
        _show_dependency_error(_IMPORT_ERROR)
        return 1

    app = None
    try:
        app = LiveEarthApp()
        app.mainloop()
        return 0
    except Exception as exc:
        report = traceback.format_exc()
        try:
            ERROR_LOG.write_text(report, encoding="utf-8")
        except OSError:
            pass
        print(report, file=sys.stderr)
        try:
            messagebox.showerror(
                "Live Earth - error",
                f"Something went wrong while starting Live Earth.\n\n{exc}\n\n"
                f"Details were written to:\n{ERROR_LOG}"
            )
        except Exception:
            pass
        return 1
    finally:
        if app is not None and getattr(app, "_closing", False) is False:
            try:
                app.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
