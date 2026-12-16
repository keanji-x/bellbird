import json

import pytest

from release_catalog import MANIFEST, catalog, table


@pytest.fixture
def manifest():
    return json.loads(MANIFEST.read_text())


def test_routes(manifest):
    public = catalog(manifest)
    for lang in ("zh", "en"):
        text = table(public, lang)
        for key, chip in public["chips"].items():
            assert chip["name"] in text
            assert (f"chip={key})" in text) == bool(chip["model"])


def test_duplicate_route(manifest):
    manifest["devices"].append(manifest["devices"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        catalog(manifest)


@pytest.mark.parametrize("field,value", [
    ("tag", "model-v4-rc1"), ("bytes", True), ("sha256", "bad"),
    ("file", "bellbird-model-v1-sd8gen3-v75.apk"),
])
def test_bad_asset(manifest, field, value):
    manifest["assets"]["model_v79"][field] = value
    with pytest.raises(ValueError):
        catalog(manifest)


def test_cross_target(manifest):
    manifest["devices"][0]["model"] = "model_v75"
    with pytest.raises(ValueError, match="Mismatched"):
        catalog(manifest)


def test_shared_route(manifest):
    chips = catalog(manifest)["chips"]
    assert {"SM8450", "SM8475"} <= set(chips["v69"]["models"])
    manifest["devices"][0]["also"] = ["sm8450"]
    with pytest.raises(ValueError, match="different targets"):
        catalog(manifest)
