"""Manual inventory checks against the separate SisuCutAI integration branch."""

import shutil

import pytest

from test_max import moving_chart, strips


@pytest.mark.parametrize("change,count,tail", [("", 6, 0), ("tail", 9, 1), ("tail-closed", 9, 1)])
def test_oriented_inventory(tmp_path, strips, monkeypatch, change, count, tail):
    from sisucutai import inventory
    from sisucutai.core import Catalog, Config, ScoutError

    if not shutil.which("ffprobe"):
        pytest.skip("Synthetic integration requires FFprobe")
    settings = tmp_path / "test.toml"
    settings.write_text("data_root = 'data'\nnative_inspector = 'sisu360'\n[vision]\nbackend = 'mock'\n",
                        encoding="utf-8")
    config = Config(settings)
    config.tools["reframe360"] = None
    monkeypatch.setattr(config, "native_tool", lambda *args: pytest.fail("unexpected legacy tool"))
    # Keep intermediate sensor packets outside the designated camera directory.
    card = tmp_path / "card"
    card.mkdir()
    original = moving_chart(tmp_path, strips, change).rename(card / "test.360")
    cat = Catalog(config)
    try:
        first = inventory.scan(cat, "p", roots=[card])
        assert not first["summary"]["unresolved"]
        asset, = first["assets"].values()
        assert asset["asset_id"] == "gopro_max-" + inventory.file_hash(original)[:20]
        assert asset["duration_ms"] == count * 40 and asset["paired_frames"] == count
        assert asset.get("max_unoriented_tail_frames", 0) == tail
        assert "_capture" not in asset
        assert asset["mapping"] == {"verified": True, "projection": "gopro_eac"}
        cat.put("manifest", "p", first)
        # Rechecking the same recording with invalid motion evidence must not
        # accept stale timing or silently remove an existing asset.
        import sisu360

        def missing_timeline(*args, **kwargs):
            raise ValueError("unusable sensor records")

        monkeypatch.setattr(sisu360, "inspect", missing_timeline)
        with pytest.raises(ScoutError, match="Previous inventory retained"):
            inventory.scan(cat, "p", roots=[card])
        assert cat.get("manifest", "p")["id"] == first["id"]
    finally:
        cat.db.close()
