"""Headless checks for Live Earth's solar math, projection and renderer.

Run from the live_earth folder:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import datetime as dt
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live_earth as app  # noqa: E402


UTC = dt.timezone.utc


class SolarPositionTests(unittest.TestCase):
    def test_reference_solar_noon_at_greenwich(self):
        # The independent sunrise/sunset reference gives solar noon at
        # 11:50:35 UTC for 0N, 0E on 2026-12-05.  The subsolar point should
        # therefore sit on the Greenwich meridian at that instant.
        when = dt.datetime(2026, 12, 5, 11, 50, 35, tzinfo=UTC)
        sun = app.solar_position(when)
        self.assertAlmostEqual(sun.subsolar_lon, 0.0, delta=0.15)
        self.assertAlmostEqual(sun.subsolar_lat, -22.40, delta=0.20)
        self.assertAlmostEqual(sun.equation_of_time_min, 9.4, delta=0.2)

    def test_solstice_declinations(self):
        june = app.solar_position(dt.datetime(2026, 6, 21, 12, 0, tzinfo=UTC))
        december = app.solar_position(
            dt.datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
        )
        self.assertGreater(june.declination, 23.2)
        self.assertLess(june.declination, 23.6)
        self.assertLess(december.declination, -23.2)
        self.assertGreater(december.declination, -23.6)

    def test_declination_matches_subsolar_latitude(self):
        sun = app.solar_position(dt.datetime(2026, 12, 6, 2, 0, tzinfo=UTC))
        self.assertEqual(sun.subsolar_lat, sun.declination)

    def test_subsolar_point_has_vertical_sun(self):
        sun = app.solar_position(dt.datetime(2026, 12, 6, 2, 0, tzinfo=UTC))
        altitude = app.solar_elevation(
            sun.subsolar_lat, sun.subsolar_lon, sun
        )
        self.assertAlmostEqual(altitude, 90.0, places=6)

    def test_antipode_has_sun_at_nadir(self):
        sun = app.solar_position(dt.datetime(2026, 12, 6, 2, 0, tzinfo=UTC))
        altitude = app.solar_elevation(
            -sun.subsolar_lat,
            app.normalize_longitude(sun.subsolar_lon + 180.0),
            sun,
        )
        self.assertAlmostEqual(altitude, -90.0, places=6)

    def test_light_phase_labels(self):
        self.assertEqual(app.light_phase(20.0), "DAYLIGHT")
        self.assertEqual(app.light_phase(0.0), "TWILIGHT")
        self.assertEqual(app.light_phase(-3.0), "TWILIGHT")
        self.assertEqual(app.light_phase(-8.0), "NAUTICAL TWILIGHT")
        self.assertEqual(app.light_phase(-15.0), "ASTRONOMICAL TWILIGHT")
        self.assertEqual(app.light_phase(-30.0), "NIGHT")

    def test_longitude_normalization(self):
        for value, expected in ((180.0, -180.0), (181.0, -179.0),
                                (-181.0, 179.0), (540.0, -180.0),
                                (0.0, 0.0)):
            self.assertAlmostEqual(app.normalize_longitude(value), expected)


class ProjectionTests(unittest.TestCase):
    def test_east_and_north_orientation(self):
        camera = app.camera_basis(0.0, 0.0)
        east = app.project_vector(app.unit_vector(0.0, 30.0), camera)
        north = app.project_vector(app.unit_vector(20.0, 0.0), camera)
        self.assertAlmostEqual(east[0], 0.5, places=6)
        self.assertAlmostEqual(east[1], 0.0, places=6)
        self.assertGreater(east[2], 0.0)
        self.assertGreater(north[1], 0.0)
        self.assertGreater(north[2], 0.0)

    def test_unprojection_round_trip(self):
        camera = app.camera_basis(23.5, -42.0)
        for lat, lon in ((0.0, 0.0), (12.3, -65.0), (-40.0, 100.0),
                         (68.0, -41.0)):
            vector = app.unit_vector(lat, lon)
            x, y, depth = app.project_vector(vector, camera)
            if depth <= 1e-9:
                continue
            result = app.unproject_point(x, y, camera)
            self.assertIsNotNone(result)
            assert result is not None
            lat2, lon2, _ = result
            self.assertAlmostEqual(lat, lat2, places=6)
            self.assertAlmostEqual(
                app.normalize_longitude(lon - lon2), 0.0, places=6
            )

    def test_points_outside_disc_are_rejected(self):
        camera = app.camera_basis(0.0, 0.0)
        self.assertIsNone(app.unproject_point(1.2, 0.0, camera))
        self.assertIsNone(app.unproject_point(0.8, 0.8, camera))

    def test_follow_view_keeps_sun_in_front(self):
        sun = app.solar_position(dt.datetime(2026, 12, 6, 2, 0, tzinfo=UTC))
        view_lat, view_lon = app.follow_view(sun)
        x, y, depth = app.sun_screen_position(view_lat, view_lon, sun)
        self.assertGreater(depth, 0.3)
        self.assertLess(x * x + y * y, 1.0)


class RendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = app.GlobeRenderer(app.ASSET_DIR)
        cls.sun = app.SolarPosition(
            when_utc=dt.datetime(2026, 12, 6, 2, 0, tzinfo=UTC),
            declination=0.0,
            equation_of_time_min=0.0,
            subsolar_lat=0.0,
            subsolar_lon=0.0,
        )

    def test_textures_are_equirectangular(self):
        self.assertEqual(self.renderer.day.shape, (1024, 2048, 3))
        self.assertEqual(self.renderer.night.shape, (1024, 2048, 3))

    def test_render_output_shape_and_alpha(self):
        diameter = 240
        image, pad = self.renderer.render(
            diameter, 0.0, 75.0, self.sun
        )
        self.assertEqual(image.mode, "RGBA")
        self.assertEqual(image.size, (diameter + 2 * pad,) * 2)
        self.assertGreater(pad, 0)
        center = (image.width // 2, image.height // 2)
        self.assertGreater(image.getpixel(center)[3], 200)
        self.assertEqual(image.getpixel((0, 0))[3], 0)

    def test_day_side_is_brighter_than_night_side(self):
        diameter = 240
        image, pad = self.renderer.render(
            diameter, 0.0, 75.0, self.sun
        )
        center = pad + diameter / 2.0

        def patch_mean(normalized_x: float) -> float:
            px = int(center + normalized_x * diameter / 2.0)
            py = int(center)
            box = image.crop((px - 8, py - 8, px + 8, py + 8))
            pixels = list(box.getdata())
            return sum(sum(p[:3]) / 3.0 for p in pixels) / len(pixels)

        # The Sun is 75 degrees west of the view centre: the left side is
        # daylight and the right side is just past the terminator.
        self.assertGreater(patch_mean(-0.38), patch_mean(0.38) + 2.0)

    def test_numpy_fallback_renderer(self):
        renderer = app.GlobeRenderer(app.ASSET_DIR)
        renderer._use_numba = False
        image, pad = renderer.render(160, 0.0, 75.0, self.sun)
        self.assertEqual(image.mode, "RGBA")
        self.assertGreater(pad, 0)
        self.assertEqual(
            image.size, (160 + 2 * pad, 160 + 2 * pad)
        )
        self.assertGreater(image.getpixel(
            (image.width // 2, image.height // 2)
        )[3], 200)

    def test_fast_and_fallback_renderers_agree(self):
        if app._numba_render_surface is None:
            self.skipTest("Numba is not installed")
        original = self.renderer._use_numba
        try:
            self.renderer._use_numba = True
            fast, _ = self.renderer.render(180, 0.0, 75.0, self.sun)
            self.renderer._use_numba = False
            fallback, _ = self.renderer.render(180, 0.0, 75.0, self.sun)
        finally:
            self.renderer._use_numba = original
        import numpy as np
        fast_arr = np.asarray(fast.convert("RGB"), dtype=np.float32)
        fallback_arr = np.asarray(fallback.convert("RGB"), dtype=np.float32)
        self.assertLess(abs(fast_arr - fallback_arr).mean(), 2.0)


if __name__ == "__main__":
    unittest.main()
