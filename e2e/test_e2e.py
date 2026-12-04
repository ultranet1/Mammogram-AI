"""Upload-to-result through the full stack in a real browser (Playwright)."""

import os
import re

import numpy as np
import pytest
from PIL import Image

playwright = pytest.importorskip("playwright.sync_api")

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8080")
USER, PASSWORD = os.environ.get("E2E_USER"), os.environ.get("E2E_PASSWORD")
SHOTS = os.environ.get("E2E_SCREENSHOTS")


def phantom_png(path):
    yy, xx = np.mgrid[0:900, 0:600]
    img = np.zeros((900, 600), np.float32)
    breast = ((xx / 450) ** 2 + ((yy - 450) / 378) ** 2) <= 1
    img[breast] = 120 + 25 * np.random.default_rng(0).random(int(breast.sum()))
    img[((xx - 210) ** 2 + (yy - 400) ** 2) <= 30 ** 2] = 225
    Image.fromarray(img.astype(np.uint8)).save(path)
    return path


@pytest.fixture(scope="module")
def page():
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        yield pg
        browser.close()
        assert not errors, errors


def shot(page, name):
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, f"{name}.png"), full_page=name.endswith("_full"))


def test_anonymous_reading_is_not_stored(page, tmp_path):
    page.goto(f"{BASE_URL}/read")
    page.wait_for_selector("text=Model ready")
    page.set_input_files("input[type=file]", phantom_png(tmp_path / "phantom.png"))
    page.wait_for_selector(".verdict", timeout=60_000)
    assert re.search(r"(Malignant|Benign) class", page.inner_text(".verdict-label"))
    assert "resnet_cam2 v1" in page.inner_text(".facts")
    assert "Not stored" in page.inner_text(".saved")
    page.click("text=Original")
    page.wait_for_selector("svg.bbox")


@pytest.mark.skipif(not (USER and PASSWORD), reason="set E2E_USER and E2E_PASSWORD")
def test_researcher_saves_opens_and_deletes_a_study(page, tmp_path):
    page.goto(f"{BASE_URL}/login")
    page.fill("input[autocomplete=username]", USER)
    page.fill("input[type=password]", PASSWORD)
    page.click("button[type=submit]")
    page.wait_for_url(re.compile(r"/read$"))
    page.check("text=Save to my studies")
    page.fill("input[placeholder^='e.g.']", "e2e case 1")
    page.set_input_files("input[type=file]", phantom_png(tmp_path / "Patient_Name_LEFT_CC.png"))
    page.wait_for_selector("text=Saved to", timeout=60_000)
    shot(page, "read_saved")

    page.click(".saved >> text=your studies")
    page.wait_for_selector(".verdict")
    assert "e2e case 1" in page.inner_text(".study-title")
    page.goto(f"{BASE_URL}/studies")
    page.wait_for_selector("text=e2e case 1")
    assert "Patient_Name" not in page.content()
    shot(page, "studies")

    page.once("dialog", lambda d: d.accept())
    page.click("tr:has-text('e2e case 1') >> text=Delete")
    page.wait_for_selector("text=e2e case 1", state="detached")


def test_results_and_model_pages(page):
    page.goto(f"{BASE_URL}/results")
    page.wait_for_selector("table")
    assert page.locator("section.result-table").count() == 4
    page.goto(f"{BASE_URL}/model")
    page.wait_for_selector(".spec")
    assert "resnet_cam2 v1" in page.inner_text(".spec")
