"""Abstract, backend-agnostic interfaces for each RSP component.

Each backend ([`xwr.rsp.numpy`][xwr.rsp.numpy], [`xwr.rsp.torch`][xwr.rsp.torch],
and [`xwr.rsp.jax`][xwr.rsp.jax]) implements the classes here under the same
names, e.g. [`xwr.rsp.numpy.AWR1843AOP`][xwr.rsp.numpy.AWR1843AOP] implements
[`AWR1843AOP`][xwr.rsp.abstract.AWR1843AOP]. These classes cannot be
instantiated directly, but can be used as types:

- [`RSP`][xwr.rsp.abstract.RSP]: radar signal processing, which documents the
    public interface of every radar-specific class.
- Radar boards (e.g. [`AWRL6888EVM`][xwr.rsp.abstract.AWRL6888EVM]): document
    each board's virtual antenna array.
- [`CFAR`][xwr.rsp.abstract.CFAR], [`CACFAR`][xwr.rsp.abstract.CACFAR], and
    [`CASOCFAR`][xwr.rsp.abstract.CASOCFAR]: detectors.
- [`PointCloud`][xwr.rsp.abstract.PointCloud]: angle of arrival estimation
    and point cloud generation.
"""

from .aoa import PointCloud
from .rsp import (
    AWR2E44PEVM,
    AWR1843AOP,
    AWR2944EVM,
    AWRL6844EVM,
    AWRL6888EVM,
    RSP,
    AWR1642Boost,
    AWR1843Boost,
)
from .spectrum import CACFAR, CASOCFAR, CFAR

__all__ = [
    "RSP",
    "AWR1642Boost",
    "AWR1843AOP",
    "AWR1843Boost",
    "AWR2944EVM",
    "AWR2E44PEVM",
    "AWRL6844EVM",
    "AWRL6888EVM",
    "CFAR",
    "CACFAR",
    "CASOCFAR",
    "PointCloud",
]
