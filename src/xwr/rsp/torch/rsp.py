"""Radar Signal Processing implementations."""

from abc import ABC

import numpy as np
import torch
from jaxtyping import Complex64, Float32, Shaped
from torch import Tensor

from xwr.rsp import abstract


class RSPTorch(abstract.RSP[Tensor], ABC):
    """Base Radar Signal Processing with common functionality."""

    def fft(
        self, array: Complex64[Tensor, "..."] | Float32[Tensor, "..."],
        axes: tuple[int, ...],
        size: tuple[int, ...] | None = None,
        shift: tuple[int, ...] | None = None
    ) -> Complex64[Tensor, "..."]:
        if array.dtype == torch.float32:
            fftd = torch.fft.rfftn(array, s=size, dim=axes)
        else:
            fftd = torch.fft.fftn(array, s=size, dim=axes)
        if shift is None:
            return fftd
        else:
            return torch.fft.fftshift(fftd, dim=shift)

    @staticmethod
    def pad(
        x: Shaped[Tensor, "..."], axis: int, size: int
    ) -> Shaped[Tensor, "..."]:
        if size <= x.shape[axis]:
            raise ValueError(
                f"Cannot zero-pad axis {axis} to target size {size}, which is "
                f"less than or equal the current size {x.shape[axis]}.")

        shape = list(x.shape)
        shape[axis] = size - x.shape[axis]
        zeros = torch.zeros(shape, dtype=x.dtype, device=x.device)

        return torch.concatenate([x, zeros], dim=axis)

    @staticmethod
    def hann(
        x: Complex64[Tensor, "..."] | Float32[Tensor, "..."], axis: int
    ) -> Complex64[Tensor, "..."] | Float32[Tensor, "..."]:
        hann = np.hanning(x.shape[axis] + 2).astype(np.float32)[1:-1]
        broadcast: list[None | slice] = [None] * x.ndim
        broadcast[axis] = slice(None)
        window = torch.from_numpy(
            (hann / np.mean(hann))[tuple(broadcast)]).to(x.device)
        return x * window

    def doppler_correction(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler tx rx range"]:
        _, n_doppler, n_tx, _, _ = rd.shape
        f = (torch.arange(n_doppler, device=rd.device, dtype=torch.float32)
             - n_doppler // 2) / n_doppler
        t = (torch.arange(n_tx, device=rd.device, dtype=torch.float32)
             * self._tx_delay(n_tx))
        angle = -2 * np.pi * torch.outer(f, t)
        phase = torch.polar(torch.ones_like(angle), angle)
        return rd * phase[None, :, :, None, None]


class AWR1843AOP(abstract.AWR1843AOP[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        _, _, tx, rx, _ = rd.shape
        if tx != 3 or rx != 4:
            raise ValueError(
                f"Expected (tx, rx)=3x4, got tx={tx} and rx={rx}.")

        return torch.swapaxes(rd, 2, 3)


class AWR1843Boost(abstract.AWR1843Boost[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        batch, doppler, tx, rx, range = rd.shape
        if tx != 3 or rx != 4:
            raise ValueError(
                f"Expected (tx, rx)=3x4, got tx={tx} and rx={rx}.")

        zeros = torch.zeros(
            (batch, doppler, 2, range), dtype=rd.dtype, device=rd.device)
        el_0 = torch.cat([zeros, rd[:, :, 1, :, :], zeros], dim=2)
        el_1 = torch.cat([rd[:, :, 0, :, :], rd[:, :, 2, :, :]], dim=2)
        return torch.stack([el_0, el_1], dim=2)


class AWR1642Boost(abstract.AWR1642Boost[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        batch, doppler, tx, rx, range = rd.shape

        # 1843Boost cast as 1642Boost
        if tx == 3:
            if rx != 4:
                raise ValueError(
                    f"Expected (tx, rx)=3x4 in 1843Boost -> 1642Boost "
                    f"emulation, got tx={tx} and rx={rx}.")
            rd = rd[:, :, [0, 2], :, :]
        else:
            if tx != 2 or rx != 4:
                raise ValueError(
                    f"Expected (tx, rx)=2x4, got tx={tx} and rx={rx}.")

        return rd.reshape(batch, doppler, 1, -1, range)


class AWRL6844EVM(abstract.AWRL6844EVM[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        _, _, tx, rx, _ = rd.shape
        if tx != 4 or rx != 4:
            raise ValueError(
                f"Expected (tx, rx)=4x4, got tx={tx} and rx={rx}.")

        tx_idx = torch.tensor(
            [[1, 1, 0, 0], [1, 1, 0, 0], [2, 2, 3, 3], [2, 2, 3, 3]],
            device=rd.device)
        rx_idx = torch.tensor(
            [[0, 3, 0, 3], [1, 2, 1, 2], [0, 3, 0, 3], [1, 2, 1, 2]],
            device=rd.device)
        phase = torch.tensor(
            [[-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1, -1, -1], [1, 1, -1, -1]],
            dtype=torch.float32, device=rd.device)
        return rd[:, :, tx_idx, rx_idx, :] * phase[None, None, :, :, None]


class AWR2944EVM(abstract.AWR2944EVM[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        batch, doppler, tx, rx, range = rd.shape
        zeros_2 = torch.zeros(
            (batch, doppler, 1, 2, range),
            dtype=torch.complex64, device=rd.device)
        zeros_6 = torch.zeros(
            (batch, doppler, 1, 6, range),
            dtype=torch.complex64, device=rd.device)
        row0 = torch.cat([zeros_2, rd[:, :, 1:2, :, :], zeros_6], dim=3)
        row1 = torch.cat(
            [rd[:, :, 0:1, :, :], rd[:, :, 2:3, :, :], rd[:, :, 3:4, :, :]],
            dim=3)
        return torch.cat([row0, row1], dim=2)

    def elevation_azimuth(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        """Calculate elevation-azimuth spectrum from range-doppler spectrum.

        !!! warning

            Special treatment is needed for the AWR2944EVM since the two
            rows of virtual elements are 0.8 wavelength apart instead of
            0.5. We compute the DTFT along the elevation axis with the
            steering matrix corresponding to the 0.8 lambda spacing.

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

        az_size = self.size.get("azimuth", mimo.shape[3])
        spectrum = self.fft(mimo, axes=(3,), shift=(3,), size=(az_size,))

        el_size = self.size.get("elevation", mimo.shape[2])
        sin_theta = 2 * torch.fft.fftshift(
            torch.fft.fftfreq(el_size, device=rd.device))
        el_elements = torch.arange(
            mimo.shape[2], dtype=torch.float32, device=rd.device)
        phases = (-2j * torch.pi * 0.8
                  * torch.outer(sin_theta, el_elements).to(torch.complex64))
        steering_matrix = torch.exp(phases)

        el_az_spectrum = torch.einsum(
            'bdear,ke->bdkar',
            spectrum, steering_matrix
        )

        return el_az_spectrum


class AWR2E44PEVM(abstract.AWR2E44PEVM[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        batch, doppler, tx, rx, range = rd.shape
        if tx != 4 or rx != 4:
            raise ValueError(
                f"Expected (tx, rx)=4x4, got tx={tx} and rx={rx}.")

        mimo = torch.zeros(
            (batch, doppler, *self._ARRAY.shape, range),
            dtype=torch.complex64, device=rd.device)
        el = torch.from_numpy(self._ARRAY.el).to(rd.device)
        az = torch.from_numpy(self._ARRAY.az).to(rd.device)
        cal = torch.from_numpy(self._ARRAY.calibration).to(rd.device)
        mimo[:, :, el, az, :] = rd * cal[None, None, :, :, None]
        return mimo


class AWRL6888EVM(abstract.AWRL6888EVM[Tensor], RSPTorch):

    def mimo_virtual_array(
        self, rd: Complex64[Tensor, "#batch doppler tx rx range"]
    ) -> Complex64[Tensor, "#batch doppler el az range"]:
        batch, doppler, tx, rx, range = rd.shape
        if tx != 16 or rx != 4:
            raise ValueError(
                f"Expected (tx, rx)=16x4, got tx={tx} and rx={rx}.")

        mimo = torch.zeros(
            (batch, doppler, *self._ARRAY.shape, range),
            dtype=torch.complex64, device=rd.device)
        el = torch.from_numpy(self._ARRAY.el).to(rd.device)
        az = torch.from_numpy(self._ARRAY.az).to(rd.device)
        cal = torch.from_numpy(self._ARRAY.calibration).to(rd.device)
        mimo[:, :, el, az, :] = rd * cal[None, None, :, :, None]
        return mimo
