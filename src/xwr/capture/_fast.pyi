"""Type stubs for the `_fast` C extension (see `_fast.c`)."""

import numpy as np

class FrameStream:
    """High-speed radar frame receiver (poll + recvmmsg + ring buffer)."""

    def __init__(
        self, fd: int, frame_size: int, batch_size: int = 64,
        ring_frames: int = 4, timeout: float = 1.0,
    ) -> None: ...

    def next_frame(self) -> tuple[float, np.ndarray, int] | None:
        """Block until one complete frame arrives.

        Returns:
            `(timestamp, data, dropped)`, or `None` on timeout. `data` is a
                zero-copy `uint8` view into the ring buffer, valid for
                `ring_frames` subsequent calls.
        """
        ...
