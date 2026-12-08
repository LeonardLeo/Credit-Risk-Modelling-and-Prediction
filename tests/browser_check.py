"""Exercise generated reports in Chromium at desktop and mobile sizes."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"


def main():
    target = OUTPUT / "screenshots"
    target.mkdir(exist_ok=True)
    paths = {"ordinal": OUTPUT / "report.html",
             "categorical": OUTPUT / "categorical" / "report.html",
             "topology": OUTPUT / "topology" / "report.html",
             "comparison": OUTPUT / "comparison.html",
             "interpretation": OUTPUT / "interpretation.html",
             "robustness": OUTPUT / "robustness.html",
             "workspace": OUTPUT / "index.html"}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for device, viewport in [("desktop", {"width": 1440, "height": 1000}),
                                 ("mobile", {"width": 390, "height": 844})]:
            page = browser.new_page(viewport=viewport, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            for name, path in paths.items():
                errors.clear()
                page.goto(path.as_uri(), wait_until="load")
                assert page.locator("h1").count() == 1, name
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), (name, device)
                if name == "workspace":
                    assert page.locator(".report-link").count() == 6
                    for link in page.locator(".report-link").all():
                        assert (path.parent / link.get_attribute("href")).is_file()
                    page.locator(".report-link").first.click()
                    assert page.locator(".diagnostic").count() == 8
                    page.go_back(wait_until="load")
                    assert page.locator(".report-link").count() == 6
                elif name == "robustness":
                    assert page.locator(".bar-row").count() == 6
                    assert page.locator("tbody tr").count() == 10
                    assert "Paired profile resampling" in page.locator("main").inner_text()
                elif name == "interpretation":
                    assert page.locator(".ablation-row").count() == 28
                    assert page.locator("details").count() == 30
                    page.locator("#row details summary").first.click()
                    assert page.locator("#row details").first.get_attribute("open") is not None
                    page.locator("#row details summary").first.click()
                elif name == "comparison":
                    assert page.locator("tbody tr").count() == 6
                    for link in page.locator("tbody a").all():
                        href = link.get_attribute("href")
                        assert (path.parent / href).is_file(), href
                else:
                    assert page.locator(".diagnostic").count() == 8, name
                    profile = page.locator(".profile-chart")
                    assert profile.count() == 1
                    if device == "mobile":
                        assert profile.evaluate("(el) => el.scrollWidth > el.clientWidth")
                        assert page.locator(".mobile-chart-note").is_visible()
                    for control in page.locator("[data-explorer]").all():
                        slider = control.locator("input")
                        slider.focus()
                        slider.press("Home")
                        assert control.locator("[data-value]").inner_text() == "0.00"
                        assert control.locator('[data-key="flagged"]').inner_text() == "100.0%"
                        slider.press("End")
                        assert control.locator("[data-value]").inner_text() == "1.00"
                        assert control.locator('[data-key="flagged"]').inner_text() == "0.0%"
                        slider.press("ArrowLeft")
                        assert control.locator("[data-value]").inner_text() == "0.99"
                        slider.evaluate("(el) => { el.value = '50'; el.dispatchEvent(new Event('input', {bubbles:true})); }")
                        assert control.locator("[data-value]").inner_text() == "0.50"
                    page.locator("#row details summary").click()
                    assert page.locator("#row details").get_attribute("open") is not None
                    page.locator("#row details summary").click()
                assert not errors, (name, device, errors)
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(target / f"{name}-{device}.png"), full_page=True)
                if device == "desktop" and name in {"workspace", "ordinal", "interpretation", "robustness"}:
                    page.screenshot(path=str(target / f"{name}-preview.png"), full_page=False)
                    if name == "ordinal":
                        page.locator("#row .diagnostic").first.scroll_into_view_if_needed()
                        page.screenshot(path=str(target / "diagnostics-preview.png"), full_page=False)
                print(f"Browser check passed: {name} / {device}")
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
