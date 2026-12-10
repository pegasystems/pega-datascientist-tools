"""Tests for the versioned docs publishing helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "docs" / "versioned_docs.py"
MODULE_SPEC = importlib.util.spec_from_file_location("versioned_docs", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"Unable to load docs helper module from {MODULE_PATH}")
versioned_docs = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(versioned_docs)


def test_normalize_version_slug_strips_tag_prefix() -> None:
    assert versioned_docs.normalize_version_slug("tag", "V5.1.0") == "5.1.0"
    assert versioned_docs.normalize_version_slug("tag", "v5.1.0") == "5.1.0"
    assert versioned_docs.normalize_version_slug("branch", "master") == "dev"


def test_build_manifest_prefers_latest_pypi_release(tmp_path: Path) -> None:
    for version in ["dev", "4.7.0", "4.7.1", "4.8.0rc1"]:
        (tmp_path / version).mkdir()

    manifest, preferred_version = versioned_docs.build_manifest(
        tmp_path,
        "https://example.com/pdstools",
        pypi_version="4.7.1",
    )

    assert preferred_version == "4.7.1"
    assert manifest[0]["version"] == "dev"
    assert manifest[0]["url"] == "https://example.com/pdstools/dev/"
    stable_entry = next(entry for entry in manifest if entry["version"] == "4.7.1")
    assert stable_entry["preferred"] is True
    assert stable_entry["url"] == "https://example.com/pdstools/latest/"
    older_entry = next(entry for entry in manifest if entry["version"] == "4.7.0")
    assert older_entry["preferred"] is False
    assert older_entry["url"] == "https://example.com/pdstools/4.7.0/"


def test_build_manifest_ignores_non_version_dirs_and_collapses_prereleases(
    tmp_path: Path,
) -> None:
    for version in [
        "dev",
        "4.7.0",
        "4.7.1",
        "5.0.0a1",
        "5.0.0b2",
        "5.0.0rc2",
        "articles",
        "autoapi",
        "latest",
    ]:
        (tmp_path / version).mkdir()

    manifest, preferred_version = versioned_docs.build_manifest(
        tmp_path,
        "https://example.com/pdstools",
        pypi_version="4.7.1",
    )

    assert preferred_version == "4.7.1"
    assert [entry["version"] for entry in manifest] == ["dev", "4.7.1", "4.7.0", "5.0.0rc2"]


def test_build_manifest_hides_prerelease_once_stable_exists(tmp_path: Path) -> None:
    for version in ["dev", "4.7.1", "5.0.0rc2", "5.0.0"]:
        (tmp_path / version).mkdir()

    manifest, preferred_version = versioned_docs.build_manifest(
        tmp_path,
        "https://example.com/pdstools",
        pypi_version="5.0.0rc2",
    )

    assert preferred_version == "5.0.0"
    assert [entry["version"] for entry in manifest] == ["dev", "5.0.0", "4.7.1"]


def test_build_manifest_falls_back_to_highest_release(tmp_path: Path) -> None:
    for version in ["dev", "4.7.0", "4.7.1"]:
        (tmp_path / version).mkdir()

    manifest, preferred_version = versioned_docs.build_manifest(
        tmp_path,
        "https://example.com/pdstools",
        pypi_version="4.6.9",
    )

    assert preferred_version == "4.7.1"
    assert any(entry["preferred"] for entry in manifest)


def test_build_manifest_falls_back_to_latest_prerelease_when_no_stable_exists(
    tmp_path: Path,
) -> None:
    for version in ["dev", "5.0.0a1", "5.0.0rc2", "5.1.0b1"]:
        (tmp_path / version).mkdir()

    manifest, preferred_version = versioned_docs.build_manifest(
        tmp_path,
        "https://example.com/pdstools",
        pypi_version="5.0.0rc2",
    )

    assert preferred_version == "5.1.0b1"
    assert [entry["version"] for entry in manifest] == ["dev", "5.1.0b1", "5.0.0rc2"]


def test_write_root_redirect_targets_latest_when_preferred_exists(tmp_path: Path) -> None:
    versioned_docs.write_root_redirect(tmp_path, "4.7.1")

    index_html = (tmp_path / "index.html").read_text()
    assert "url=latest/" in index_html
    assert 'href="latest/"' in index_html


def test_write_root_redirect_falls_back_to_dev_when_no_preferred(tmp_path: Path) -> None:
    versioned_docs.write_root_redirect(tmp_path, None)

    index_html = (tmp_path / "index.html").read_text()
    assert "url=dev/" in index_html
    assert 'href="dev/"' in index_html


def test_write_latest_aliases_copies_full_release_and_writes_legacy_redirects(
    tmp_path: Path,
) -> None:
    version_root = tmp_path / "4.7.1"
    (version_root / "articles").mkdir(parents=True)
    (version_root / "autoapi").mkdir(parents=True)
    (version_root / "_static").mkdir(parents=True)
    (version_root / "index.html").write_text("release home")
    (version_root / "articles" / "Example_ADM_Analysis.html").write_text("article")
    (version_root / "autoapi" / "index.html").write_text("api")
    (version_root / "_static" / "version-switcher.js").write_text("console.log('switcher');")
    (version_root / "searchindex.js").write_text("Search.setIndex({});")

    # Pre-existing stale file in latest/ should be removed when refreshed.
    stale_dir = tmp_path / "latest"
    stale_dir.mkdir()
    (stale_dir / "obsolete.html").write_text("stale")

    versioned_docs.write_latest_aliases(
        tmp_path,
        "https://example.com/pdstools",
        "4.7.1",
    )

    latest_home = tmp_path / "latest" / "index.html"
    latest_article = tmp_path / "latest" / "articles" / "Example_ADM_Analysis.html"
    latest_api = tmp_path / "latest" / "autoapi" / "index.html"
    latest_static = tmp_path / "latest" / "_static" / "version-switcher.js"
    latest_search = tmp_path / "latest" / "searchindex.js"
    legacy_article = tmp_path / "articles" / "Example_ADM_Analysis.html"
    legacy_api = tmp_path / "autoapi" / "index.html"

    # /latest/ holds the actual content and static assets, not redirect stubs.
    assert latest_home.read_text() == "release home"
    assert latest_article.read_text() == "article"
    assert latest_api.read_text() == "api"
    assert latest_static.read_text() == "console.log('switcher');"
    assert latest_search.read_text() == "Search.setIndex({});"
    assert not (tmp_path / "latest" / "obsolete.html").exists()

    # The numbered release directory remains untouched.
    assert (version_root / "index.html").read_text() == "release home"

    # Legacy root-level paths redirect to /latest/, not to the numbered release.
    assert "url=https://example.com/pdstools/latest/articles/Example_ADM_Analysis.html" in (legacy_article.read_text())
    assert "url=https://example.com/pdstools/latest/autoapi/index.html" in (legacy_api.read_text())
