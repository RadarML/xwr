"""Radar Signal Processing for batched 4D spectrum.

!!! warning "Image Axis Order"

    Elevation and azimuth axes are in "image order": increasing index is
    down and to the right, respectively.

??? question "Byte order: when do I `sample_swap`?"

    If you are using the `xwr` stack, use the default `sample_swap=False`,
    which corresponds to [`MSB_LSB_IQ`][xwr.radar.defines.SampleSwap], the only
    option supported by the source-available TI firmware. If processing data
    collected using other systems (in particular, mmWave studio, which has its
    own closed-source firmware which supports `MSB_LSB_QI`), you may need to
    set `sample_swap=True` if this option was enabled.

To use the RSP:

1. Pick your backend. Currently, we support numpy, jax, and pytorch.

    !!! note

        Each RSP backend is not imported by default; you must explicitly import
        the backend you want to use, and make sure its dependencies are
        installed (pytorch, jax, etc).
        ```python
        from xwr.rsp import numpy as rsp
        # or
        from xwr.rsp import jax as rsp
        ```

2. Select the appropriate radar model. Each backend has one class per
    supported board (e.g. [`AWR1843AOP`][xwr.rsp.abstract.AWR1843AOP]), which
    documents that board's antenna array.
3. Import the RSP class matching your backend and radar:
    ```python
    from xwr.rsp.abstract import RSP
    from xwr.rsp.torch import AWR1843AOP

    rsp: RSP = AWR1843AOP()
    ```

    !!! tip

        Use [`xwr.rsp.abstract.RSP`][xwr.rsp.abstract.RSP] as the type for a
        generic RSP, and `RSP[np.ndarray]`, `RSP[jax.Array]`,
        `RSP[torch.Tensor]`, etc for a RSP with a specific backend.

4. If point cloud processing is desired, use the matching `CFAR` class for your
    backend.

    !!! note

        We currently provide implementations of `CA-CFAR` and `CFAR-CASO`
        for each backend.
"""
from jaxtyping import install_import_hook

with install_import_hook("xwr.rsp", "beartype.beartype"):
    from . import abstract as abstract

    # Backwards compatibility; documented in `xwr.rsp.abstract`.
    # These aliases will be removed in a later version.
    from .abstract import CACFAR as CACFAR
    from .abstract import CASOCFAR as CASOCFAR
    from .abstract import CFAR as CFAR
    from .abstract import RSP as RSP
    from .abstract import PointCloud as PointCloud
    from .generic import (
        ArrayLike,
        DensePoints,
        Detection,
        SignalCube,
        iq_from_iiqq,
        iqiq_from_iiqq,
    )


__all__ = [
    "ArrayLike", "iq_from_iiqq", "iqiq_from_iiqq",
    "Detection", "SignalCube", "DensePoints",
]
