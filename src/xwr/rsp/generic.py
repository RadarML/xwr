"""Backend-agnostic components."""

from dataclasses import dataclass
from typing import (
    Any,
    Literal,
    Protocol,
    cast,
    runtime_checkable,
)

import numpy as np
from jaxtyping import Bool, Complex64, Float, Float32, Int16


@runtime_checkable
class ArrayLike(Protocol):
    """Array with shape and dtype.

    This is the bound of the `TArray` type parameter of backend-agnostic
    components, and is satisfied by numpy `np.ndarray`, jax `jax.Array`, and
    torch `Tensor`.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...


@staticmethod
def _check_backend(x: ArrayLike) -> Literal["jax", "torch", "numpy"]:
    """Check the backend of the array-like object without importing.

    - We assume that `numpy` is always available since it's a required
        dependency, and relatively cheap to initialize.
    - For jax, we check for the presence `.at` attribute, which denotes
        jax-specific syntax for index updates.
    - For torch, we check for `.to`, which is a torch-specific method for
        device transfers.

    Args:
        x: Array-like object to check.

    Returns:
        Backend name as a string.
    """
    if isinstance(x, np.ndarray):
        return "numpy"
    elif hasattr(x, "at"):
        return "jax"
    elif hasattr(x, "to"):
        return "torch"
    else:
        raise TypeError(
            f"Unsupported array-like type: {type(x)}. "
            "Expected numpy.ndarray, jax.Array, or torch.Tensor.")



def iqiq_from_iiqq[TArray: ArrayLike](
    iiqq: Int16[TArray, "... n"],
    sample_swap: bool = False,
) -> Int16[TArray, "... n/2 2"]:
    """Un-interleave IIQQ data.

    Type Parameters:
        TArray: This function is multi-backend, and supports numpy
            `np.ndarray`, jax `jax.Array`, and torch `Tensor`.

    Args:
        iiqq: interleaved IIQQ data; see [`RadarFrame`][xwr.capture.types.].
        sample_swap: if `True`, swap the I and Q components in the output.

    Returns:
        IQ data in an uninterleaved format with a trailing I/Q axis.
    """
    shape = (*iiqq.shape[:-1], iiqq.shape[-1] // 2)
    i_idx, q_idx = (1, 0) if sample_swap else (0, 1)

    backend = _check_backend(iiqq)
    if backend == "numpy":
        assert isinstance(iiqq, np.ndarray)

        iq = np.zeros((*shape, 2), dtype=np.int16)
        iq[..., 0::2, q_idx] = iiqq[..., 0::4]
        iq[..., 1::2, q_idx] = iiqq[..., 1::4]
        iq[..., 0::2, i_idx] = iiqq[..., 2::4]
        iq[..., 1::2, i_idx] = iiqq[..., 3::4]
        return cast(Int16[TArray, "... n/2 2"], iq)

    elif backend == "jax":
        from jax import numpy as jnp
        assert isinstance(iiqq, jnp.ndarray)

        iq = jnp.zeros(
            (*shape, 2), dtype=jnp.int16
        ).at[..., 0::2, q_idx].set(iiqq[..., 0::4]
        ).at[..., 1::2, q_idx].set(iiqq[..., 1::4]
        ).at[..., 0::2, i_idx].set(iiqq[..., 2::4]
        ).at[..., 1::2, i_idx].set(iiqq[..., 3::4])
        return cast(Int16[TArray, "... n/2 2"], iq)

    else:  # backend == "torch"
        import torch
        assert isinstance(iiqq, torch.Tensor)

        iq = torch.zeros((*shape, 2), dtype=torch.int16, device=iiqq.device)
        iq[..., 0::2, q_idx] = iiqq[..., 0::4]
        iq[..., 1::2, q_idx] = iiqq[..., 1::4]
        iq[..., 0::2, i_idx] = iiqq[..., 2::4]
        iq[..., 1::2, i_idx] = iiqq[..., 3::4]
        return cast(Int16[TArray, "... n/2 2"], iq)


def iq_from_iiqq[TArray: ArrayLike](
    iiqq: Int16[TArray, "... n"] | Complex64[TArray, "... _n"],
    sample_swap: bool = False,
) -> Complex64[TArray, "... n2"]:
    """Un-interleave IIQQ data.

    !!! info

        The default `sample_swap = False` corresponds to the
        [`MSB_LSB_IQ`][xwr.radar.defines.SampleSwap] byte order used by `xwr`.

        In this case, `MSB_LSB_IQ` means that I is the MSB and Q is the LSB.
        However, the data stream is little-endian, which means Q actually comes
        before I, leading to the actual physical layout being QQII and so on.

    Type Parameters:
        TArray: This function is multi-backend, and supports numpy
            `np.ndarray`, jax `jax.Array`, and torch `Tensor`.

    Args:
        iiqq: interleaved IIQQ data; see [`RadarFrame`][xwr.capture.types.].
            If already complex, leave it as is.
        sample_swap: if `True`, swap the I and Q components so that the
            output is `Q + j*I` instead of `I + j*Q`.

    Returns:
        Complex IQ data.
    """
    shape = (*iiqq.shape[:-1], iiqq.shape[-1] // 2)

    backend = _check_backend(iiqq)
    if backend == "numpy":
        assert isinstance(iiqq, np.ndarray)

        if iiqq.dtype == np.complex64:
            return iiqq
        iq = np.zeros(shape, dtype=np.complex64)
        if sample_swap:
            iq[..., 0::2] = iiqq[..., 0::4] + 1j * iiqq[..., 2::4]
            iq[..., 1::2] = iiqq[..., 1::4] + 1j * iiqq[..., 3::4]
        else:
            iq[..., 0::2] = 1j * iiqq[..., 0::4] + iiqq[..., 2::4]
            iq[..., 1::2] = 1j * iiqq[..., 1::4] + iiqq[..., 3::4]
        return cast(Complex64[TArray, "... n/2"], iq)

    elif backend == "jax":
        from jax import numpy as jnp
        assert isinstance(iiqq, jnp.ndarray)

        if iiqq.dtype == jnp.complex64:
            return iiqq
        if sample_swap:
            iq = jnp.zeros(
                shape, dtype=jnp.complex64
            ).at[..., 0::2].set(iiqq[..., 0::4] + 1j * iiqq[..., 2::4]
            ).at[..., 1::2].set(iiqq[..., 1::4] + 1j * iiqq[..., 3::4])
        else:
            iq = jnp.zeros(
                shape, dtype=jnp.complex64
            ).at[..., 0::2].set(1j * iiqq[..., 0::4] + iiqq[..., 2::4]
            ).at[..., 1::2].set(1j * iiqq[..., 1::4] + iiqq[..., 3::4])
        return cast(Complex64[TArray, "... n/2"], iq)

    else: # backend == "torch"
        import torch
        assert isinstance(iiqq, torch.Tensor)

        if iiqq.dtype == torch.complex64:
            return iiqq
        iq = torch.zeros(shape, dtype=torch.complex64, device=iiqq.device)
        if sample_swap:
            iq[..., 0::2] = iiqq[..., 0::4] + 1j * iiqq[..., 2::4]
            iq[..., 1::2] = iiqq[..., 1::4] + 1j * iiqq[..., 3::4]
        else:
            iq[..., 0::2] = 1j * iiqq[..., 0::4] + iiqq[..., 2::4]
            iq[..., 1::2] = 1j * iiqq[..., 1::4] + iiqq[..., 3::4]
        return cast(Complex64[TArray, "... n/2"], iq)


def _to_float32[TArray: ArrayLike](
    x: Int16[TArray, "..."] | Float32[TArray, "..."]
) -> Float32[TArray, "..."]:
    backend = _check_backend(x)
    if backend == "numpy":
        assert isinstance(x, np.ndarray)
        return cast(Float32[TArray, "..."], x.astype(np.float32))
    elif backend == "jax":
        from jax import numpy as jnp
        assert isinstance(x, jnp.ndarray)
        return cast(Float32[TArray, "..."], x.astype(jnp.float32))
    else:  # backend == "torch"
        import torch
        assert isinstance(x, torch.Tensor)
        return cast(Float32[TArray, "..."], x.float())


type SignalCube[TArray: ArrayLike] = (
    Float[TArray, "batch doppler tx rx range"]
    | Float[TArray, "batch doppler range"]
    | Float[TArray, "batch doppler el az range"])
"""Accepted detector input. A virtual array cube, an angle spectrum, or
    an already-combined range-doppler image.
"""


@dataclass
class Detection[TArray: ArrayLike]:
    """Detected objects, and the statistics they were detected from.

    Type Parameters:
        TArray: Generic backend, e.g., `np.ndarray`, jax `jax.Array`, or
            torch `Tensor`.

    Attributes:
        mask: cfar detected object mask.
        signal: non-coherently integrated power across the channel axes, i.e.
            the range-doppler spectrum used for detection.
        snr: signal to noise ratio, as a linear power ratio.
    """

    mask: Bool[TArray, "batch range doppler"]
    signal: Float[TArray, "batch range doppler"]
    snr: Float[TArray, "batch range doppler"]


@dataclass
class DensePoints[TArray: ArrayLike]:
    """A dense radar point cloud, and the points in it which are valid.

    Type Parameters:
        TArray: Generic backend, e.g., `np.ndarray`, jax `jax.Array`, or
            torch `Tensor`.

    Attributes:
        mask: mask of valid points, i.e. the CFAR detection mask combined with
            the angular bounds set by `angle_fov`.
        points: all possible radar points, where the trailing axis holds
            `(x, y, z, v)`.
    """

    mask: Bool[TArray, "batch range doppler"]
    points: Float32[TArray, "batch range doppler 4"]
