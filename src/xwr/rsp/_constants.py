"""Backend-independent virtual array geometry and calibration.

See the corresponding board in [`xwr.rsp.abstract`][xwr.rsp.abstract] (e.g.,
[`AWRL6888EVM`][xwr.rsp.abstract.AWRL6888EVM]) for details.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VirtualArray:
    """Virtual array position and phase calibration of each (tx, rx) pair.

    Attributes:
        el: elevation index of each (tx, rx); 0 is up (image order).
        az: azimuth index of each (tx, rx).
        shape: virtual array shape (elevation, azimuth).
        calibration: unit-magnitude phase correction of each (tx, rx).
    """

    el: np.ndarray
    az: np.ndarray
    shape: tuple[int, int]
    calibration: np.ndarray


def _unit_phase(re_im: np.ndarray) -> np.ndarray:
    """Convert `(..., 2)` (Re, Im) pairs to unit-magnitude complex64."""
    c = re_im[..., 0] + 1j * re_im[..., 1]
    return (c / np.abs(c)).astype(np.complex64)


# TI `antennaCalibParams` for the AWR2E44P, as (Im(Q), Re(I)) per TX-RX pair
# in TX-major, RX-minor order.
_AWR2E44P_QI = np.array([
    [0.6718, 0.3970], [0.5714, 0.5259], [-0.0907, 0.8665],
    [0.0989, -0.9754], [0.8083, 0.0366], [0.7769, 0.2025],
    [0.3331, 0.8275], [-0.3769, -0.9263], [-0.6290, -0.4124],
    [-0.5234, -0.5298], [0.1282, -0.8125], [-0.1418, 0.9100],
    [0.5869, 0.3367], [0.4966, 0.4459], [-0.0732, 0.7262],
    [0.0808, -0.8108]])

AWR2E44P = VirtualArray(
    el=np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]]),
    az=np.array([
        [0, 2, 7, 9], [3, 5, 10, 12], [6, 8, 13, 15], [9, 11, 16, 18]]),
    shape=(2, 19),
    calibration=_unit_phase(_AWR2E44P_QI[:, ::-1]).reshape(4, 4),
)


# TI `compRangeBiasAndRxChanPhase` for the AWRL6888EVM, excluding the leading
# range bias, as (Re, Im) per RX chain; one row per chirp slot. Source:
# `mmwave_l_sdk_{version}/examples/mmw_demo/mmwave_demo_L688x/profiles/
# profile_8T8R_tdm.cfg`.
_AWRL6888_RE_IM = np.array([
    [0.12087, 0.19660, -0.10342, 0.21609, -0.42792, -0.29734, -0.53109, -0.09694],
    [-0.07475, -0.27053, 0.13933, -0.21205, 0.39096, 0.42558, 0.80347, 0.43634],
    [-0.09095, 0.25783, -0.28356, 0.06454, 0.08816, -0.53468, -0.14678, -0.55148],
    [0.20000, -0.27487, 0.30910, -0.02338, -0.21630, 0.55871, -0.08312, 0.82233],
    [0.21498, -0.11059, 0.21324, 0.12333, -0.55400, 0.29647, -0.35827, 0.49100],
    [-0.28427, 0.05688, -0.20338, -0.16217, 0.62439, -0.18612, 0.82026, -0.38472],
    [0.21541, 0.14833, -0.01147, 0.26646, -0.59729, -0.34488, -0.66099, -0.04423],
    [-0.19447, -0.24246, 0.05524, -0.27635, 0.51272, 0.47706, 0.84307, 0.53781],
    [0.12349, 0.25251, -0.14238, 0.24885, -0.14851, -0.47495, -0.37736, -0.36972],
    [-0.06873, -0.33379, 0.18454, -0.22966, 0.08840, 0.52451, 0.25120, 0.59857],
    [-0.10961, 0.22560, -0.25738, 0.02878, 0.19583, -0.49201, -0.04146, -0.53768],
    [0.20457, -0.22605, 0.26833, 0.00783, -0.29264, 0.48573, -0.20415, 0.69670],
    [0.24238, -0.09038, 0.21091, 0.15542, -0.41290, 0.27007, -0.25526, 0.42491],
    [-0.31011, 0.02178, -0.19037, -0.19111, 0.48299, -0.22925, 0.49817, -0.44428],
    [0.22775, 0.10133, 0.04338, 0.25819, -0.35094, -0.17731, -0.41329, 0.00960],
    [-0.23911, -0.19779, -0.00323, -0.26883, 0.36584, 0.25458, 0.49123, 0.14393],
]).reshape(16, 4, 2)

# Chirp slot `s` is TX `s // 2` with RX bank `s % 2`. This follows the TI
# `antGeometryTX` / `antGeometryRX` layout, except that elevation is reversed
# so that the output is in image order; the directions were verified on
# hardware.
_AWRL6888_TX, _AWRL6888_BANK = np.divmod(np.arange(16), 2)

AWRL6888 = VirtualArray(
    el=np.repeat((7 - _AWRL6888_TX)[:, None], 4, axis=1),
    az=(1 - _AWRL6888_TX % 2 + _AWRL6888_BANK)[:, None] + 2 * np.arange(4),
    shape=(8, 9),
    calibration=_unit_phase(_AWRL6888_RE_IM),
)
