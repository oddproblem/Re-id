"""Render docs/pipeline-animation.html into docs/images/pipeline-animation.gif.

GitHub READMEs cannot run JavaScript, so the HTML animation is captured frame by
frame (it is a pure function of time) and encoded as a looping GIF.

Needs: playwright (+ Chrome), ffmpeg on PATH.
    python scripts/render_animation.py [--fps 10] [--width 960]
"""
import argparse
import pathlib
import shutil
import subprocess
import tempfile

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "pipeline-animation.html"
OUT = ROOT / "docs" / "images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=960)
    a = ap.parse_args()

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="reid_frames_"))
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1344, "height": 900}, device_scale_factor=1)
        page.goto(SRC.as_uri())
        page.wait_for_timeout(500)
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(800)
        dur = page.evaluate("parseFloat(document.getElementById('time').textContent.split('/')[1].split(':')[0])*60"
                            "+parseFloat(document.getElementById('time').textContent.split('/')[1].split(':')[1])")
        canvas = page.locator("#cv")
        n = int(dur * a.fps)
        for i in range(n):
            page.evaluate(f"window.__setT({i / a.fps})")
            canvas.screenshot(path=str(tmp / f"f{i:05d}.png"))
        browser.close()

    OUT.mkdir(parents=True, exist_ok=True)
    vf = f"fps={a.fps},scale={a.width}:-1:flags=lanczos"
    gif = OUT / "pipeline-animation.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "f%05d.png"),
                    "-vf", f"{vf},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                    "-loop", "0", str(gif)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{gif.name}: {gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
