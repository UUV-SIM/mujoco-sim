import struct

import numpy as np
import pytest

from uuv_mujoco.subsea.field import (
    Observation,
    _comparison_features,
    _comparison_html,
    _held_out_comparison,
    decode_record,
    features,
    summarize,
)


def payload(image, repeats=2):
    rows, cols = image.shape
    size = rows * cols
    pair = struct.pack('<I6sIII5sII', 6, b'height', rows, size, 5, b'width', cols, size)
    return (struct.pack('<4I', 7, 10, 123, 0) + struct.pack('<I', 2 * repeats)
            + pair * repeats + struct.pack('<2I', 0, size) + image.astype('<f4').tobytes())


def test_decode_and_corrupt_records():
    data = payload(np.arange(12).reshape(3, 4))
    record = decode_record(data, 42)
    assert (record.sequence, record.stamp_ns, record.receipt_ns, record.layout_repeats) == (7, 10_000_000_123, 42, 2)
    assert record.image.shape == (3, 4)
    for broken in (data[:-1], data[:60] + b'X' + data[61:], data[:8] + struct.pack('<I', 1_000_000_000) + data[12:],
                   payload(np.array([[0., np.nan], [1., 2.]])), payload(np.array([[0., -1.], [1., 2.]]))):
        with pytest.raises(ValueError):
            decode_record(broken)


def test_features_and_timestamp_validation():
    assert features(np.zeros((2, 2)))['centroid_row'] is None
    f = features(np.array([[0., 0.], [0., 2.]]))
    assert (f['zero_fraction'], f['centroid_row'], f['centroid_beam']) == (.75, 1, 1)
    records = [Observation(i, t, t, '', 1, np.ones((2, 2))) for i, t in enumerate((0, 100_000_000, 200_000_000))]
    summary, _ = summarize(records)
    assert summary['hz'] == pytest.approx(10)
    with pytest.raises(ValueError):
        summarize([records[0], records[0]])
    with pytest.raises(ValueError):
        summarize([records[0], Observation(2, 1, 1, '', 1, np.ones((3, 2)))])


def test_holdout_and_html():
    measured = np.array([[0., 0.], [1., 1.]])
    simulated = np.array([[1e-6, 1e-6], [1., 1.]])
    pairs = [_comparison_features(measured, simulated) for _ in range(6)]
    report = _held_out_comparison(pairs)
    assert report['fit_frames'] == 3 and report['holdout_frames'] == 3
    assert report['raw_zero_fraction_abs_error']['mean'] == .5
    assert report['display_floor_zero_fraction_abs_error']['mean'] == 0
    assert report['raw_row_profile_total_variation']['mean'] < 1e-5
    page = _comparison_html(report, [(measured, simulated, 2, 1.)])
    assert 'Held-out array statistics' in page and 'unknown' in page.lower()
    assert not _held_out_comparison(pairs[:2])['available']


def test_heatmap_preserves_fine_returns_and_embeds_full_resolution():
    import base64
    import zlib

    from uuv_mujoco.subsea.field import _heatmap_png

    image = np.zeros((257, 129), dtype=np.float32)
    image[137, 73] = 4
    encoded, peak = _heatmap_png(image)
    png = base64.b64decode(encoded)
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    assert struct.unpack_from('>II', png, 16) == (129, 257)
    offset = 8
    compressed = b''
    while offset < len(png):
        size = struct.unpack_from('>I', png, offset)[0]
        kind = png[offset+4:offset+8]
        if kind == b'IDAT':
            compressed += png[offset+8:offset+8+size]
        offset += size + 12
    rows = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8).reshape(257, 130)
    assert peak == 4 and rows[137, 74] == 255
    assert np.count_nonzero(rows[:, 1:]) == 1
    page = _comparison_html({'available': False}, [(image, image, 7, 1.)])
    assert page.count('data:image/png;base64,') == 2
    assert 'No pooling' in page and 'usage terms' in page


def test_timeline_pairs_time_and_preserves_holdout_label(tmp_path):
    import base64

    import numpy as np

    from uuv_mujoco.subsea.field_review import write_timeline

    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    rows = [(1000000000+i*100000000, i, .5, a, a) for i in range(4)]
    camera = base64.b64encode(b'jpeg').decode()
    path = tmp_path / 'timeline.html'
    stats = write_timeline(path, iter(rows), -42., [(1000000000, camera)])
    assert stats == {"frames": 4, "optical_matches": 1, "tolerance_ms": 70, "max_abs_offset_ms": 0.}
    np.testing.assert_array_equal(a, np.arange(16).reshape(4, 4))
    html = path.read_text()
    assert '1000000000,0,0.5' in html
    assert "'Fit':'Holdout'" in html
    assert 'No optical frame within 70 ms' in html
    assert camera in html
    assert 'https://' not in html
