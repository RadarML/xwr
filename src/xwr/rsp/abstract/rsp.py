"""Abstract radar signal processing."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Literal

from jaxtyping import Complex64, Float32, Int16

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
