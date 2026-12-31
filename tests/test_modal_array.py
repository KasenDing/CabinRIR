"""Offline modal sampling checks with unequal microphone site sizes."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

HZ = np.arange(12, 15) * (24_000 / 2040)
S = np.ones((8, 3))
R = np.ones((14, 3))


@pytest.fixture
def modal(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _modal_array

    return _modal_array


def test_tone_spacing_and_duration(modal: ModuleType) -> None:
    # At 85 ms these tones are consecutive DFT bins. Halving the observation
    # leaves the two-tone Gram matrix with eigenvalues 1 ± the Dirichlet kernel.
    full = modal.report(HZ, S, R, 2040)
    for label in ("7–8", "7–9"):
        assert f"| {label} | 1.00000 | 1.00000 |" in full
    rho = 1 / (1020 * np.sin(np.pi / 2040))
    half = modal.report(HZ, S, R, 1020)
    assert f"| 7–8 | {np.sqrt(1 - rho):.5f} | {np.sqrt(1 + rho):.5f} |" in half


def test_signed_site_sampling_and_omission_ties(modal: ModuleType) -> None:
    sources = S.copy()
    sources[:, 0] = np.arange(8) - 3
    receivers = np.zeros_like(R)
    receivers[4:8, 0] = [1, -1, 1, -1]  # Opposite signs at each of sites 3 and 4.
    receivers[:, 1] = 1
    receivers[12, 2] = 2  # Site 7 has only one microphone.
    result = modal.report(HZ, sources, receivers, 2040)
    assert f"| {np.sqrt(5.5):.5f} | 0.50000 | S4 | 0.00000 |" in result
    assert f"| 1.00000 | {np.sqrt(4 / 8):.5f} | S1 | 1.00000 |" in result
    assert f"| 0.50000 | 1.00000 | 3, 4 | 0.00000 | {np.sqrt(2 / 6):.5f} |" in result
    # Dropping site 7 makes the three-mode sample rank deficient with any other site.
    assert "| 1, 7 | 0.00000 |" in result
    signs = [-1, 1, -1]
    assert result == modal.report(HZ, sources * signs, receivers * signs, 2040)


def test_invalid_inputs_and_unsupported_corner(modal: ModuleType) -> None:
    incomplete = R.copy()
    incomplete[0, 0] = np.nan
    for f, s, r, n in (
        (HZ[::-1], S, R, 2040),
        (HZ * 0, S, R, 2040),
        (HZ, S[:-1], R, 2040),
        (HZ, S, R[4:], 2040),
        (HZ, S, incomplete, 2040),
        (HZ, S, R.astype(complex), 2040),
        (HZ, S, R, 2),
        (HZ, S, R, 2040.0),
    ):
        with pytest.raises(ValueError):
            modal.report(f, s, r, n)


def test_layout_requires_verified_archive(modal: ModuleType, tmp_path: Path) -> None:
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"invalid archive")
    with pytest.raises(ValueError, match="wrong size"):
        modal.load_layout(archive)


def test_only_score_complete_wave_layout(modal: ModuleType) -> None:
    # Only M1–4 use the lower x interval. The other points share a complete stencil.
    points = np.zeros((22, 3))
    points[:8, 0] = points[12:, 0] = 0.20
    axes = (np.array([0.60, 0.70, 0.90]), np.array([-0.50, -0.40]), np.array([1.2, 1.22, 1.3]))
    field = np.ones((3, 2, 3, 3))
    field[0, :, 2, 2] = np.nan
    modes = modal.ModeFields(axes, field)
    with pytest.raises(ValueError, match="eight sources"):
        modal.sampling_report(16, modes, HZ, points[:-1], 2040)
    result = modal.sampling_report(16, modes, HZ, points, 2040)
    assert result.count("unsupported points M1, M2, M3, M4") == 2
    assert "1.21 m, unsupported points none" in result
    assert result.count(modal.report(HZ, S, R, 2040)) == 1
    # Reverse the supported heights. Never score a replacement layout.
    field.fill(1)
    field[0, :, 0, 0] = np.nan
    result = modal.sampling_report(12, modes, HZ, points, 2040)
    assert result.count("unsupported points none") == 2
    assert "1.21 m, unsupported points M1, M2, M3, M4" in result
    assert "σmin" not in result


def test_requested_prediction_requires_the_complete_layout(
    modal: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    import _mode_prediction

    predict = Mock(return_value="site errors")
    monkeypatch.setattr(_mode_prediction, "prediction_report", predict)
    fields = Mock()
    fields.sample.return_value = np.vstack((S, R))
    records = np.empty((8, 14, 2040)), np.empty((6, 14, 2040))
    result = modal.sampling_report(16, fields, HZ, np.zeros((22, 3)), 2040, measurements=records)
    assert result.count("site errors") == 1
    predict.assert_called_once()
    args = predict.call_args.args
    np.testing.assert_array_equal(args[1], S)
    np.testing.assert_array_equal(args[2], R)
    assert args[3] is records[0] and args[4] is records[1]
    fields.sample.return_value[8] = np.nan
    modal.sampling_report(12, fields, HZ, np.zeros((22, 3)), 2040, measurements=records)
    predict.assert_called_once()
