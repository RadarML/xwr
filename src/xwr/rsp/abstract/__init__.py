"""Abstract, backend-agnostic interfaces for each RSP component.

Each backend ([`xwr.rsp.numpy`][xwr.rsp.numpy], [`xwr.rsp.torch`][xwr.rsp.torch],
and [`xwr.rsp.jax`][xwr.rsp.jax]) implements the classes here, e.g.
[`xwr.rsp.numpy.CACFAR`][xwr.rsp.numpy.CACFAR] implements
[`CACFAR`][xwr.rsp.abstract.CACFAR]. These classes cannot be instantiated
directly, but can be used as types:

- [`RSP`][xwr.rsp.abstract.RSP]: radar signal processing, which documents the
    public interface of every radar-specific class.
- [`CFAR`][xwr.rsp.abstract.CFAR], [`CACFAR`][xwr.rsp.abstract.CACFAR], and
    [`CASOCFAR`][xwr.rsp.abstract.CASOCFAR]: detectors.
- [`PointCloud`][xwr.rsp.abstract.PointCloud]: angle of arrival estimation
    and point cloud generation.
"""

from .aoa import PointCloud
from .rsp import RSP
from .spectrum import CACFAR, CASOCFAR, CFAR

__all__ = ["RSP", "CFAR", "CACFAR", "CASOCFAR", "PointCloud"]
