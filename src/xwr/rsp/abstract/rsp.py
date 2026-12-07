"""Abstract radar signal processing and supported radar boards."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Literal

from jaxtyping import Complex64, Float32, Int16

from .. import _constants
from ..generic import ArrayLike, _to_float32, iq_from_iiqq


class RSP[TArray: ArrayLike](ABC):
    """Abstract, backend-agnostic Radar Signal Processing base class.

    !!! info

        This class documents the public interface for all radar signal
        processing (RSP) classes, except where otherwise noted.

    Type Parameters:
        TArray: Generic backend, e.g., `np.ndarray`, jax `jax.Array`, or
            torch `Tensor`.
    """

    SAMPLE_TYPE: Literal["IQ", "I"] = "IQ"

    def __init__(
        self, window: bool | Mapping[
            Literal["range", "doppler", "azimuth", "elevation"], bool] = False,
        size: Mapping[
            Literal["range", "doppler", "azimuth", "elevation"], int] = {},
        sample_swap: bool = False,
        doppler_correction: bool = False,
        tx_delay: float | None = None,
    ) -> None:
        # NOTE: this docstring is merged into the documentation of every RSP
        # subclass (`merge_init_into_class`), so it should stay generic. Its
        # summary line is not rendered (`ignore_init_summary`).
        """Configuration options shared by all RSP implementations.

        Args:
            window: whether to apply a hanning window. If `bool`, the same
                option is applied to all axes. If `dict`, specify per axis with
                keys "range", "doppler", "azimuth", and "elevation".
            size: target size for each axis after zero-padding, specified by
                axis. If an axis is not specified, it is not padded.
            sample_swap: if `True`, swap the I and Q components when
                un-interleaving IIQQ data. Ignored for real-only radars
                (`SAMPLE_TYPE = "I"`).
            doppler_correction: if `True`, apply
                [`doppler_correction`][xwr.rsp.abstract.RSP.doppler_correction] to the
                range-doppler spectrum in `__call__`, before the angle FFTs.
            tx_delay: delay between consecutive TX chirps, as a fraction of
                the chirp loop, used by
                [`doppler_correction`][xwr.rsp.abstract.RSP.doppler_correction].
                `None` uses `1 / N_tx`.
        """
        if tx_delay is not None and tx_delay <= 0:
            raise ValueError(
                f"tx_delay must be positive, got {tx_delay}.")

        self.window: dict[
            Literal["range", "doppler", "azimuth", "elevation"], bool]
        self._default_window: bool | dict[
            Literal["range", "doppler", "azimuth", "elevation"], bool]

        if isinstance(window, bool):
            self.window = {}
            self._default_window = window
        else:
            self.window = dict(window)
            self._default_window = False

        self.size = size
        self.sample_swap = sample_swap
        self._doppler_correction = doppler_correction
        self.tx_delay = tx_delay

    @abstractmethod
    def fft(
        self, array: Complex64[TArray, "..."] | Float32[TArray, "..."],
        axes: tuple[int, ...],
        size: tuple[int, ...] | None = None,
        shift: tuple[int, ...] | None = None
    ) -> Complex64[TArray, "..."]:
        """Compute FFT on the specified axes of the array.

        Args:
            array: Input array.
            size: Target size for each axis after FFT (or `None` to use the
                input size).
            axes: Axes along which to compute the FFT.
            shift: Axes to shift after FFT, if any.

        Returns:
            FFT of the input array along the specified axes. If the input
                array is real-valued, the output is the non-negative frequency
                terms of the FFT along the specified axes (with length
                `n // 2 + 1`).
        """
        ...

    @staticmethod
    @abstractmethod
    def hann(
        x: Complex64[TArray, "..."] | Float32[TArray, "..."], axis: int
    ) -> Complex64[TArray, "..."] | Float32[TArray, "..."]:
        """Apply a Hann window to the specified axis of the time signal data.

        Args:
            x: time signal data.
            axis: Axis along which to apply the Hann window.

        Returns:
            Time signal data with the Hann window applied along the specified
                axis.
        """
        ...

    def doppler_range(
        self, x: Complex64[TArray, "#batch doppler tx rx range"]
            | Float32[TArray, "#batch doppler tx rx range"]
    ) -> Complex64[TArray, "#batch doppler2 tx rx range2"]:
        """Calculate range-doppler spectrum from time signal data.

        Args:
            x: IQ (complex64) or in-phase-only (float32) data.

        Returns:
            Computed range-doppler spectrum, with windowing if specified.
        """
        if self.window.get("range", self._default_window):
            x = self.hann(x, 4)
        if self.window.get("doppler", self._default_window):
            x = self.hann(x, 1)

        if self.SAMPLE_TYPE == "I":
            # Double range bins for in-phase-only.
            nrange = x.shape[-1] // 2
            range_bins = self.size.get("range", nrange) * 2
        else:
            range_bins = self.size.get("range", x.shape[4])

        rd = self.fft(
            x, axes=(1, 4), shift=(1,),
            size=(self.size.get("doppler", x.shape[1]), range_bins))

        return rd

    def _tx_delay(self, n_tx: int) -> float:
        """Delay between consecutive TX chirps, as a fraction of a loop."""
        delay = 1 / n_tx if self.tx_delay is None else self.tx_delay
        if delay * n_tx > 1 + 1e-6:
            raise ValueError(
                f"tx_delay={delay} with {n_tx} TXs exceeds one chirp "
                f"loop; tx_delay must be at most 1 / N_tx = {1 / n_tx}.")
        return delay

    @abstractmethod
    def doppler_correction(
        self, rd: Complex64[TArray, "#batch doppler tx rx range"]
    ) -> Complex64[TArray, "#batch doppler tx rx range"]:
        """Compensate the Doppler-induced phase shift across TDM-MIMO TXs.

        In TDM-MIMO, TX antennas transmit one after another within each chirp
        loop, so a moving target picks up an extra phase on the `t`-th TX of
        `2 * pi * f * t * s`, where `f` is its Doppler frequency in cycles
        per loop and `s` is `tx_delay`, the delay between consecutive TX
        chirps as a fraction of the loop. This multiplies each
        (doppler bin, TX) by the conjugate phase:
        ```
        rd[:, k, t] *= exp(-2j * pi * (k - D // 2) / D * t * s)
        ```

        !!! info

            This is applied by [`__call__`][xwr.rsp.abstract.RSP.__call__] only when
            the RSP is created with `doppler_correction=True`. Otherwise,
            apply it manually between the range-doppler and angle steps:
            ```python
            rd = rsp.doppler_range(x)
            rd = rsp.doppler_correction(rd)
            spec = rsp.elevation_azimuth(rd)
            ```

        !!! warning

            Must be applied to the raw `tx` axis (i.e., before
            `mimo_virtual_array`), whose order is the TX transmission order.

            The default `s = 1 / N_tx` assumes the TX chirps fill the loop
            back-to-back. If the doppler axis is formed from a slower loop,
            e.g. stacked single-loop frames (continuous chirping), set
            `tx_delay = (idle_time + ramp_end_time) / (frame_period * 1e3)`
            ([`XWRConfig.tx_delay`][xwr.XWRConfig]).

        Args:
            rd: complex range-doppler spectrum, with the doppler axis
                fft-shifted (as returned by `doppler_range`).

        Returns:
            Phase-corrected range-doppler spectrum.
        """
        ...

    @abstractmethod
    def mimo_virtual_array(
        self, rd: Complex64[TArray, "#batch doppler tx rx range"]
    ) -> Complex64[TArray, "#batch doppler elevation azimuth range"]:
        """Set up MIMO virtual array from range-doppler spectrum.

        Args:
            rd: complex range-doppler spectrum.

        Returns:
            Computed MIMO virtual array, in elevation-azimuth order.
        """
        ...

    def elevation_azimuth(
        self, rd: Complex64[TArray, "#batch doppler tx rx range"]
    ) -> Complex64[TArray, "#batch doppler el az range"]:
        """Calculate elevation-azimuth spectrum from range-doppler spectrum.

        Args:
            rd: range-doppler spectrum.

        Returns:
            Computed elevation-azimuth spectrum, with windowing and padding if
                specified.
        """
        mimo = self.mimo_virtual_array(rd)

        if self.window.get("elevation", self._default_window):
            mimo = self.hann(mimo, 2)
        if self.window.get("azimuth", self._default_window):
            mimo = self.hann(mimo, 3)

        return self.fft(
            mimo, axes=(2, 3), shift=(2, 3),
            size=(
                self.size.get("elevation", mimo.shape[2]),
                self.size.get("azimuth", mimo.shape[3])))

    def __call__(
        self, x: Complex64[TArray, "#batch doppler tx rx _range"]
            | Float32[TArray, "#batch doppler tx rx _range"]
            | Int16[TArray, "#batch doppler tx rx _range"]
    ) -> Complex64[TArray, "#batch doppler2 el az _range"]:
        """Process time signal data to compute elevation-azimuth spectrum.

        Args:
            x: IQ data in complex or interleaved int16 IQ format, or
                in-phase-only data in float32 format.

        Returns:
            Computed doppler-elevation-azimuth-range spectrum.
        """
        for i, size in enumerate(x.shape):
            if size == 0:
                raise ValueError(
                    f"Input array has zero-length dimension {i}: {x.shape}")

        if self.SAMPLE_TYPE == "IQ":
            x = iq_from_iiqq(x, sample_swap=self.sample_swap)
        else:
            x = _to_float32(x)

        dr = self.doppler_range(x)
        if self._doppler_correction:
            dr = self.doppler_correction(dr)
        drae = self.elevation_azimuth(dr)
        return drae


class AWR1843AOP[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWR1843AOP.

    !!! info "Antenna Array"

        In the TI AWR1843AOP, the MIMO virtual array is arranged in a 2D grid:
            ```
            1-1 2-1 3-1   ^
            1-2 2-2 3-2   | Up
            1-3 2-3 3-3
            1-4 2-4 3-4 (TX-RX pairs)
            ```
    """


class AWR1843Boost[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWR1843Boost.

    !!! info "Antenna Array"

        In the TI AWR1843Boost, the MIMO virtual array has resolution 2x8, with
        a single 1/2-wavelength elevated middle antenna element:
        ```
        TX-RX:  2-1 2-2 2-3 2-4           ^
        1-1 1-2 1-3 1-4 3-1 3-2 3-3 3-4   | Up
        ```
    """


class AWR1642Boost[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for the AWR1642 or AWR1843 with TX2 disabled.

    !!! info "Antenna Array"

        The TI AWR1642Boost (or AWR1843Boost with TX2 disabled) has a
        1x8 linear MIMO array:
        ```
        1-1 1-2 1-3 1-4 2-1 2-2 2-3 2-4
        ```
    """


class AWRL6844EVM[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWRL6844.

    !!! info "Antenna Array"

        The AWRL6844 has a 4x4 MIMO virtual array with λ/2 spacing:
        ```
        2-1 2-4 1-1 1-4   ^
        2-2 2-3 1-2 1-3   | Up
        3-1 3-4 4-1 4-4
        3-2 3-3 4-2 4-3 (TX-RX pairs)
        ```

    !!! info "TX Phase Relationship"

        TX1 and TX3 are in phase with each other. TX2 and TX4 are also in
        phase with each other, but are 180° out of phase with TX1 and TX3.
        Their contributions to the virtual array are negated accordingly.

        Source: Table 3-1, *EVM User's Guide: AWRL6844EVM IWRL6844EVM*.
    """

    SAMPLE_TYPE = "I"


class AWR2944EVM[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWR2944EVM.

    !!! info "Antenna Array"

        The AWR2944EVM has a virtual array on a 2x12 grid:
        ```
                2-1 2-2 2-3 2-4
        1-1 1-2 1-3 1-4 3-1 3-2 3-3 3-4 4-1 4-2 4-3 4-4
        ```
        The horizontal spacing is 1/2 wavelength, and the vertical spacing is
        0.8 wavelength.
    """

    SAMPLE_TYPE = "I"


class AWR2E44PEVM[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWR2E44PEVM.

    !!! info "Antenna Array"

        The AWR2E44PEVM (launch-on-package antennas) has a sparse virtual
        array on a 2x19 grid with 1/2 wavelength spacing in both azimuth and
        elevation:
        ```
                                            4-1     4-2                 4-3     4-4   ^
        1-1     1-2 2-1     2-2 3-1 1-3 3-2 1-4 2-3     2-4 3-3     3-4               | Up
        ```
        Empty positions are filled with zeros, which raises the angular
        sidelobes compared to a filled array.

    !!! info "Channel Phase Calibration"

        The AWR2E44PEVM channels have large phase offsets, including a ~180°
        inversion of TX3 and RX4, so each TX-RX pair is multiplied by a
        unit-magnitude phase correction before forming the virtual array.
        The corrections are the phases of `antennaCalibParams` in the TI DDM
        demo profiles for the AWR2E44P
        (`mmwave_mcuplus_sdk_{version}/ti/demo/awr2x44P/mmw_ddm/profiles/awr2E44P`),
        which are given in `Im(Q) Re(I)` order; amplitudes are not corrected.

        Source: `antGeometryCfg` in the TI demo profiles for the AWR2E44P
        (`mmwave_mcuplus_sdk_{version}/ti/demo/awr2x44P/mmw_tdm/profiles/awr2E44P`),
        which use the TX1, TX2, TX3, TX4 chirp order.
    """

    SAMPLE_TYPE = "I"

    # Virtual array geometry and phase calibration; see
    # `xwr/rsp/_constants.py`.
    _ARRAY = _constants.AWR2E44P


class AWRL6888EVM[TArray: ArrayLike](RSP[TArray], ABC):
    """Radar Signal Processing for AWRL6888EVM.

    !!! warning "Nonstandard Chirp Order"

        Since the AWRL6888 has only 4 RX chains, each of the 8 TX chains fires
        twice per chirp loop, once per RX bank. As such, the data is reported
        as 16 "TX" chirp slots x 4 RX chains; see
        [`AWRL6888`][xwr.radar.AWRL6888].

    !!! info "Antenna Array"

        The AWRL6888EVM has a staggered virtual array on an 8x9 grid, where
        each row (elevation) corresponds to one TX, and the two RX banks are
        interleaved in azimuth:
        ```
          az: 0   1   2   3   4   5   6   7   8
        el 0: A   B   A   B   A   B   A   B         <- TX slot 7 (chirps 14, 15)
        el 1:     A   B   A   B   A   B   A   B     <- TX slot 6 (chirps 12, 13)
        ...
        el 6: A   B   A   B   A   B   A   B         <- TX slot 1 (chirps 2, 3)
        el 7:     A   B   A   B   A   B   A   B     <- TX slot 0 (chirps 0, 1)
        ```
        That is, chirp slot `s` and RX chain `k` is at elevation
        `7 - s // 2` and azimuth `[1, 0, 1, 0, 1, 0, 1, 0][s // 2] + 2 * k +
        s % 2`.
    """

    SAMPLE_TYPE = "I"

    # Virtual array geometry and phase calibration; see
    # `xwr/rsp/_constants.py`.
    _ARRAY = _constants.AWRL6888
