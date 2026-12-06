# Live Earth

A maximized Tkinter window showing Earth with the **real current sunlight**:
the daylit hemisphere, the moving terminator, and the point on Earth where the
Sun is directly overhead right now.

No location access, API key, or network connection is required at runtime.

## Run it

Double-click **`run_live_earth.bat`**, or open a terminal in this folder:

```powershell
python -m pip install -r requirements.txt
python live_earth.py
```

Requires Python 3.10+ with Tkinter, plus `numpy` and `Pillow` (both listed in
`requirements.txt`). The two Earth textures are already included in `assets/`.

**Smooth dragging:** when [Numba](https://numba.pydata.org/) is installed (it is
included in `requirements.txt`), the globe shader is JIT-compiled and every
drag frame is rendered at full resolution in native code. The compiled shader
is cached beside the script after the first launch; that first launch can take
an extra moment while it compiles. If Numba is unavailable, the app still
works and falls back to a lower-resolution interactive preview with a
full-quality frame after the mouse is released.

## Controls

| Input | Action |
| --- | --- |
| Drag the globe | Spin the view; switches from sun-following to free view |
| Move over the globe | Sample the coordinates, solar altitude, and lighting phase |
| Double-click / `S` | Return to the sun-following view |
| Arrow keys | Nudge the view |
| `F11` | Toggle fullscreen |
| `Esc` | Leave fullscreen if active, otherwise close |

The top-right clock is local time. The solar computation itself always uses
UTC, so the displayed local time never changes where the terminator lies.

## What is live, and what is not

- **Live:** the Sun's declination, the equation of time, the subsolar point,
  the terminator, the solar altitude under your pointer, and the clock. These
  are recalculated every second from the computer's UTC clock; the globe image
  is repainted at least every 15 seconds (and continuously while you drag).
- **Not live:** the surface image and city lights are NASA composite imagery,
  not a current satellite view. The Sun's lighting geometry is drawn over that
  static map.
- **Rendering:** the fast interactive shader is optional. See the note above;
  everything remains offline either way.

The solar position uses the NOAA/Meeus low-precision solar equations:
geometric mean longitude and anomaly, equation of center, apparent longitude,
true obliquity, equation of time, and the resulting subsolar latitude and
longitude. This is far more precise than the globe's visible resolution (and
avoids a large ephemeris download).

## Files

```
live_earth.py            app, astronomy, projection and globe renderer
assets/earth_day_2048.jpg    NASA Blue Marble equirectangular texture
assets/earth_night_2048.jpg  NASA Black Marble night lights
tests/test_live_earth.py     headless checks for solar math, projection, renderer
requirements.txt
run_live_earth.bat
LICENSE
```

The first launch after deleting Python's `__pycache__` directory may spend a
second or two compiling the Numba shader; later launches reuse that cache.

Run the tests with:

```powershell
python -m unittest discover -s tests -v
```

## Imagery credit

- Day map: NASA Earth Observatory, **Blue Marble: Next Generation with
  Topography and Bathymetry**, July 2004.
  <https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography-bathymetry>
- Night lights: NASA Earth Observatory, **Earth at Night (Black Marble)**,
  2016 colour map.
  <https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps>
- The 2048 × 1024 resized copies are from the public-domain NASA imagery in
  [amCharts geodata](https://github.com/amcharts/amcharts5/tree/master/packages/geodata/images).

NASA imagery is in the public domain and does not imply NASA endorsement of
this project.

## Notes

- The app follows the computer clock. If the system clock is wrong, the Sun's
  position will be wrong by the same amount.
- If the textures are missing or unreadable, a dialog points at the missing
  file; an unexpected startup error is also written to `live_earth_error.log`
  next to the script.

## License

This project is released into the public domain under
[The Unlicense](LICENSE).

---

Built with **DeepSeek Harness** and the DeepSeek Flash coding agent.

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
