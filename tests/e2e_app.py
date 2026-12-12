from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "reports" / "app_screens"
PORT = 8599
URL = f"http://localhost:{PORT}"


def wait_server(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).read() == b"ok":
                return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("Streamlit server did not start")


def wait_idle(page, timeout=120_000):
    page.wait_for_timeout(800)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_timeout(500)


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ROOT / "data" / "processed" / "index.csv").set_index("image_id")
    test_ids = (ROOT / "data" / "splits" / "test.txt").read_text().split()
    sub = idx.loc[test_ids]
    pos = ROOT / sub[(sub.fractured == 1) & (sub.n_instances >= 1)].iloc[0].path
    neg = ROOT / sub[sub.fractured == 0].iloc[0].path
    bad = SHOTS / "not_an_image.png"
    bad.write_bytes(b"this is not an image")

    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                             "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    report = {}
    try:
        wait_server()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            # tall viewport: Streamlit scrolls inside its own container, so full_page screenshots
            # would only capture the first screen
            page = browser.new_page(viewport={"width": 1400, "height": 2600})

            page.goto(URL)
            wait_idle(page)
            assert page.get_by_text("Bone Fracture Detection & Segmentation").first.is_visible()
            page.screenshot(path=str(SHOTS / "01_home.png"), full_page=True)
            report["home"] = "ok"

            for name, img in (("positive", pos), ("negative", neg)):
                page.goto(f"{URL}/Fracture_Detection")
                wait_idle(page)
                page.locator("input[type=file]").set_input_files(str(img))
                wait_idle(page)
                page.get_by_role("button", name="🔍 Analyse").click()
                page.wait_for_selector(".verdict", timeout=120_000)
                wait_idle(page)
                verdict = page.locator(".verdict").inner_text().strip()
                exc = page.locator("[data-testid=stException]").count()
                assert exc == 0, "exception rendered on detection page"
                assert page.get_by_text("Download annotated image").count() >= 1
                page.screenshot(path=str(SHOTS / f"02_detection_{name}.png"), full_page=True)
                report[f"detection_{name}"] = {"image": img.name, "verdict": verdict}

            page.goto(f"{URL}/Fracture_Detection")
            wait_idle(page)
            page.locator("input[type=file]").set_input_files(str(bad))
            wait_idle(page)
            assert page.get_by_text("could not be decoded").count() >= 1
            page.screenshot(path=str(SHOTS / "03_invalid_upload.png"), full_page=True)
            report["invalid_upload"] = "graceful error shown"

            page.goto(f"{URL}/Mathematical_Morphology")
            wait_idle(page)
            page.locator("input[type=file]").set_input_files(str(pos))
            wait_idle(page)
            assert page.locator("[data-testid=stException]").count() == 0
            page.screenshot(path=str(SHOTS / "04_morphology.png"), full_page=True)
            page.get_by_role("tab", name="All operations side by side").click()
            wait_idle(page)
            page.screenshot(path=str(SHOTS / "05_morphology_all.png"), full_page=True)
            report["morphology"] = "ok"

            page.goto(f"{URL}/Model_Performance")
            wait_idle(page)
            assert page.locator("[data-testid=stException]").count() == 0
            page.screenshot(path=str(SHOTS / "06_performance.png"), full_page=True)
            report["performance"] = "ok"

            page.goto(f"{URL}/About")
            wait_idle(page)
            assert page.get_by_text("not a medical device").count() >= 1
            page.screenshot(path=str(SHOTS / "07_about.png"), full_page=True)
            report["about"] = "ok"
            browser.close()
    finally:
        proc.terminate()
        bad.unlink(missing_ok=True)
    (SHOTS / "e2e_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
