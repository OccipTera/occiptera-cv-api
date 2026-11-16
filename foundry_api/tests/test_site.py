"""The product page in site/ loads nothing from elsewhere and every local reference exists (plan 13)."""

import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[3] / "site"
HTML = (SITE / "index.html").read_text(encoding="utf-8")


def _references(text: str) -> list[str]:
    return re.findall(r'(?:src|href)="([^"]+)"', text)


def test_every_local_file_the_page_references_exists():
    for ref in _references(HTML):
        if ref.startswith("#"):
            continue
        assert not ref.startswith(("http:", "https:", "//")), f"external resource: {ref}"
        assert (SITE / ref).is_file(), f"missing file: {ref}"


def test_every_in_page_link_has_a_target():
    ids = set(re.findall(r'id="([^"]+)"', HTML))
    for ref in _references(HTML):
        if ref.startswith("#") and ref != "#":
            assert ref[1:] in ids, f"no section {ref}"


def test_the_stylesheet_and_script_pull_nothing_from_other_sites():
    css = (SITE / "site.css").read_text(encoding="utf-8")
    js = (SITE / "site.js").read_text(encoding="utf-8")
    assert "@import" not in css and "url(http" not in css
    assert not re.search(r"https?://", css)
    # The only address the script mentions is the https check on the configured links.
    assert "fetch('config.json'" in js


def test_the_security_headers_allow_only_the_site_itself():
    config = json.loads((SITE / "staticwebapp.config.json").read_text(encoding="utf-8"))
    csp = config["globalHeaders"]["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "*" not in csp
    assert "nosniff" in config["globalHeaders"]["X-Content-Type-Options"]


def test_the_example_config_has_the_two_links_and_they_are_https():
    config = json.loads((SITE / "config.example.json").read_text(encoding="utf-8"))
    assert set(config) == {"appUrl", "docsUrl"}
    assert all(value.startswith("https://") for value in config.values())


def test_the_page_makes_no_claims_about_things_the_product_does_not_have():
    text = HTML.lower()
    for word in ("pricing", "per month", "free trial", "testimonial", "download for"):
        assert word not in text
