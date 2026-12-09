from pathlib import Path

import pytest

from core.validation import ValidationError, analyze_site, load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"


def fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def feat(kind, coords, gtype="Polygon"):
    return {
        "type": "Feature",
        "properties": {"type": kind},
        "geometry": {"type": gtype, "coordinates": coords},
    }


SQUARE = [[[79.0, 21.1], [79.01, 21.1], [79.01, 21.11], [79.0, 21.11], [79.0, 21.1]]]


def test_valid_sample_site():
    result = load_and_analyze(SAMPLE)
    assert result.utm_epsg == 32644
    assert 0.9e6 < result.gross_area_m2 < 1.1e6
    assert len(result.no_build) == 1
    assert 0 < result.no_build_area_m2 < result.gross_area_m2
    assert result.net_area_m2 == pytest.approx(result.gross_area_m2 - result.no_build_area_m2)
    assert result.warnings == []


def test_missing_site_boundary():
    with pytest.raises(ValidationError, match="No site boundary"):
        analyze_site(fc(feat("no_build", SQUARE)))


def test_empty_geometry():
    with pytest.raises(ValidationError, match="empty"):
        analyze_site(fc(feat("site", [], "Polygon")))


def test_null_geometry():
    f = {"type": "Feature", "properties": {"type": "site"}, "geometry": None}
    with pytest.raises(ValidationError, match="no geometry"):
        analyze_site(fc(f))


def test_bowtie_polygon_rejected():
    bowtie = [[[79.0, 21.1], [79.01, 21.11], [79.01, 21.1], [79.0, 21.11], [79.0, 21.1]]]
    with pytest.raises(ValidationError, match="self-intersecting"):
        analyze_site(fc(feat("site", bowtie)))


def test_out_of_bounds_coordinates():
    bad = [[[200.0, 21.1], [201.0, 21.1], [201.0, 21.2], [200.0, 21.2], [200.0, 21.1]]]
    with pytest.raises(ValidationError, match="bounds"):
        analyze_site(fc(feat("site", bad)))


def test_no_build_partially_outside_is_clipped():
    outside = [[[79.005, 21.105], [79.02, 21.105], [79.02, 21.115], [79.005, 21.115], [79.005, 21.105]]]
    result = analyze_site(fc(feat("site", SQUARE), feat("no_build", outside)))
    assert len(result.no_build) == 1
    assert result.site.contains(result.no_build[0].buffer(-1e-9))
    assert 0 < result.no_build_area_m2 < result.gross_area_m2 / 2
    assert any("clipped" in w for w in result.warnings)


def test_no_build_fully_outside_is_ignored():
    far = [[[80.0, 22.0], [80.01, 22.0], [80.01, 22.01], [80.0, 22.01], [80.0, 22.0]]]
    result = analyze_site(fc(feat("site", SQUARE), feat("no_build", far)))
    assert result.no_build == []
    assert result.net_area_m2 == pytest.approx(result.gross_area_m2)
    assert any("outside" in w for w in result.warnings)
