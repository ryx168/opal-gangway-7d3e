# 360 panoramas, sharper

Regenerates the AI-styled 360° panoramas of a cruise-ship 3D explorer at 4096×2048, on a GitHub Actions CPU runner.

- `base/<id>.jpg` – each venue rendered from the 3D model (equirectangular, 1536×768): the starting picture.
- `prev/<id>.jpg` – the earlier AI picture (1024×512), for comparison and for the upscale-only mode.
- `gen.py` – `regen` (SSD-1B img2img, wraps left/right) or `upscale` (Real-ESRGAN ×4 only); see its docstring.
- Actions → **pano** → Run workflow. Results are the run's artifacts (`out/<mode>/<id>.jpg`, `sheet_<mode>.jpg`).

Every output is an AI illustration, not a photograph of the venue.
