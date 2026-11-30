"""High level radar capture system API."""

from dataclasses import dataclass

from . import radar
from .capture import DCA1000EVM, defines

SPEED_OF_LIGHT = 299792458
"""Speed of light, in m/s."""

@dataclass
class XWRConfig:
    """Radar configuration.

    The [TI mmWave sensing estimator](
    https://dev.ti.com/gallery/view/mmwave/mmWaveSensingEstimator/ver/2.4.0/)
    may be helpful for creating a configuration.

    !!! info

        Attributes marked with *(derived)* are computed from other attributes,
        i.e., are `@property` attributes.

    Attributes:
        device: radar device type, or the name of a radar device class in
            [`xwr.radar`][xwr.radar].
        frequency: base frequency, in GHz.
        idle_time: radar timing parameters; in microseconds.
        adc_start_time: radar timing parameters; in microseconds.
        ramp_end_time: radar timing parameters; in microseconds.
        tx_start_time: radar timing parameters; in microseconds.
        freq_slope: chirp slope, in MHz/us.
        adc_samples: number of samples per chirp. Must be a power of two.
        sample_rate: ADC sampling rate, in KHz.
        frame_length: number of chirps per TX antenna per frame. Must be a
            power of two.
        frame_period: periodicity of frames, in ms.
        port: Control serial port (usually `/dev/ttyACM0`). Use `None` to
            auto-detect; see [`XWRBase`][xwr.radar.XWRBase].
        device_name: *(derived)* Device class name; used as constraint lookup key.
        device_type: *(derived)* Radar device type.
        num_tx: *(derived)* Number of TX antennas.
        num_rx: *(derived)* Number of RX antennas.
        shape: *(derived)* Radar data cube shape.
        raw_shape: *(derived)* Radar IIQQ data shape.
        frame_size: *(derived)* Radar data cube size, in bytes.
        chirp_time: *(derived)* Per-TX antenna inter-chirp time T_c, in microseconds.
        tx_spacing: *(derived)* Delay between consecutive TX chirps, as a
            fraction of the chirp loop period.
        frame_time: *(derived)* Total radar frame time, in ms.
        sample_time: *(derived)* Total sampling time T_s, in us.
        bandwidth: *(derived)* Sampled bandwidth (the part of the ramp
            sampled by the ADC), in MHz; determines range resolution.
        ramp_bandwidth: *(derived)* Total bandwidth swept by the chirp ramp,
            in MHz.
        range_resolution: *(derived)* Range resolution, in m.
        max_range: *(derived)* Maximum range, in m.
        wavelength: *(derived)* Center wavelength, in m.
        doppler_resolution: *(derived)* Doppler resolution, in m/s.
        max_doppler: *(derived)* Maximum doppler velocity, in m/s.
        throughput: *(derived)* Average throughput, in bits/sec.
    """

    device: type[radar.XWRBase] | str
    frequency: float
    idle_time: float
    adc_start_time: float
    ramp_end_time: float
    tx_start_time: float
    freq_slope: float
    adc_samples: int
    sample_rate: int
    frame_length: int
    frame_period: float
    port: str | None = None

    @property
    def device_name(self) -> str:
        return self.device_type.__name__

    @property
    def device_type(self) -> type[radar.XWRBase]:
        if isinstance(self.device, str):
            try:
                return getattr(radar, self.device)
            except AttributeError:
                raise ValueError(f"Unknown radar device: {self.device}")
        else:
            return self.device

    @property
    def num_tx(self) -> int:
        return self.device_type.NUM_TX

    @property
    def num_rx(self) -> int:
        return self.device_type.NUM_RX

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (
            self.frame_length, self.num_tx, self.num_rx, self.adc_samples)

    @property
    def raw_shape(self) -> tuple[int, int, int, int]:
        return (
            self.frame_length, self.num_tx, self.num_rx, self.adc_samples
            * self.device_type.BYTES_PER_SAMPLE // 2)

    @property
    def frame_size(self) -> int:
        return (self.frame_length * self.num_tx * self.num_rx *
                self.adc_samples * self.device_type.BYTES_PER_SAMPLE)

    @property
    def chirp_time(self) -> float:
        return (self.idle_time + self.ramp_end_time) * self.num_tx

    @property
    def tx_spacing(self) -> float:
        if self.frame_length == 1:
            return (
                (self.idle_time + self.ramp_end_time)
                / (self.frame_period * 1e3))
        return 1 / self.num_tx

    @property
    def frame_time(self) -> float:
        return self.chirp_time * self.frame_length / 1e3

    @property
    def sample_time(self) -> float:
        return self.adc_samples / self.sample_rate * 1e3

    @property
    def bandwidth(self) -> float:
        return self.freq_slope * self.sample_time

    @property
    def ramp_bandwidth(self) -> float:
        return self.freq_slope * self.ramp_end_time

    @property
    def range_resolution(self) -> float:
        return SPEED_OF_LIGHT / (2 * self.bandwidth * 1e6)

    @property
    def max_range(self) -> float:
        # The range FFT of real-only samples is conjugate-symmetric, so only
        # half of the bins are unique.
        if self.device_type.BYTES_PER_SAMPLE == 2:
            return self.range_resolution * self.adc_samples / 2
        return self.range_resolution * self.adc_samples

    @property
    def wavelength(self) -> float:
        offset_time = self.adc_start_time + self.sample_time / 2
        return SPEED_OF_LIGHT / (
            self.frequency * 1e9 + self.freq_slope * (offset_time) * 1e6)

    @property
    def doppler_resolution(self) -> float:
        return (
            self.wavelength / (2 * self.frame_length * self.chirp_time * 1e-6))

    @property
    def max_doppler(self) -> float:
        return self.wavelength / (4 * self.chirp_time * 1e-6)

    @property
    def throughput(self) -> float:
        return self.frame_size * 8 / self.frame_period * 1e3

    def as_dict(self) -> dict[str, float | int]:
        """Export as dictionary."""
        RADAR_PROPERTIES = [
            "frequency", "idle_time", "adc_start_time", "ramp_end_time",
            "tx_start_time", "freq_slope", "adc_samples", "sample_rate",
            "frame_length", "frame_period"]
        return {k: getattr(self, k) for k in RADAR_PROPERTIES}

    def as_intrinsics(self) -> dict:
        """Export as intrinsics dictionary."""
        RADAR_INTRINSICS = [
            "shape", "range_resolution", "doppler_resolution"]
        return {k: getattr(self, k) for k in RADAR_INTRINSICS}


@dataclass
class DCAConfig:
    """DCA1000EVM Capture card configuration.

    Attributes:
        sys_ip: system IP; should be manually configured with a subnet mask of
            `255.255.255.0`.
        fpga_ip: FPGA IP address; either hard-coded or configured.
        data_port: data network port number.
        config_port: configuration network port number.
        timeout: Time to wait for data before a stream ends, and for
            responses from the capture card; in seconds.
        socket_buffer: Network read buffer size; should be less than
            [`rmem_max`](https://www.kernel.org/doc/html/latest/admin-guide/sysctl/net.html#rmem-max).
        delay: Packet delay for the capture card, in microseconds.
    """

    sys_ip: str = "192.168.33.30"
    fpga_ip: str = "192.168.33.180"
    data_port: int = 4098
    config_port: int = 4096
    timeout: float = 1.0
    socket_buffer: int = 6291456
    delay: float = 5.0

    @property
    def throughput(self) -> float:
        """Theoretical maximum data rate, in bits/sec."""
        packet_time = (
            defines.DCAConstants.DCA_PACKET_SIZE
            * 8 / defines.DCAConstants.DCA_BITRATE + self.delay / 1e6)
        return 1 / packet_time * defines.DCAConstants.DCA_PACKET_SIZE * 8

    def create(self) -> DCA1000EVM:
        """Initialize and setup capture card from this configuration."""
        dca = DCA1000EVM(
            sys_ip=self.sys_ip, fpga_ip=self.fpga_ip,
            data_port=self.data_port, config_port=self.config_port,
            timeout=self.timeout, socket_buffer=self.socket_buffer)
        try:
            dca.setup(delay=self.delay)
        except BaseException:
            dca.close()
            raise
        return dca
