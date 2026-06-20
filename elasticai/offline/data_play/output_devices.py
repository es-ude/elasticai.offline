from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .sound_card import TranslatorSoundCard


class ReplayTargets(Enum):
    """Hardware targets for replaying / exporting pre-recorded data.

    The values are the names used in configuration files. Strings are converted case-insensitive
    (ReplayTargets("MXO4_CSV") is ReplayTargets.Mxo4Csv).

    Mxo4Csv:        Oscilloscope MXO4, data exported as CSV file
    PlayerNumpy:    DensPP Player, data as numpy array with shape (num_samples, num_channels)
    PlayerSd:       DensPP Player, data as text file for the SD card
    SoundCard:      Sound card of the computer, data as normalized audio signal
    """

    Mxo4Csv = "mxo4_csv"
    PlayerNumpy = "player_numpy"
    PlayerSd = "player_sd"
    SoundCard = "soundcard"

    @property
    def device_name(self) -> str:
        """Name of the hardware device behind the target"""
        match self:
            case ReplayTargets.Mxo4Csv:
                return "OscilloscopeMOX4"
            case ReplayTargets.PlayerNumpy | ReplayTargets.PlayerSd:
                return "DensPPPlayer"
            case ReplayTargets.SoundCard:
                return "SoundCard"

    @classmethod
    def _missing_(cls, value: object) -> "ReplayTargets | None":
        if isinstance(value, str):
            for member in cls:
                if member.value == value.lower():
                    return member
        return None


@dataclass(frozen=True)
class HardwareSpecs:
    """Specification of the output hardware behind a replay target
    Attributes:
        target (ReplayTargets): Target hardware / export format
        num_channels (int): Number of DAC channels
        max_sampling_rate (float): Maximum sampling rate in Hz
        voltage_max (float): Maximum absolute output voltage in V
        voltage_resolution (float | None): Quantization step of the output voltage in V (None: no quantization)
        max_samples (int | None): Maximum number of samples per channel of one replay (None: unlimited)
    """

    target: ReplayTargets
    num_channels: int
    max_sampling_rate: float
    voltage_max: float = 5.0
    voltage_resolution: float | None = None
    max_samples: int | None = None

    @property
    def device_name(self) -> str:
        return self.target.device_name


def hardware_specs(target: ReplayTargets, output_open: bool = False) -> HardwareSpecs:
    """Specification of the output hardware of a replay target

    Args:
        target (ReplayTargets): Target hardware / export format
        output_open (bool): Only for Mxo4Csv: output is open (+/-10V) or 50 Ohm (+/-5V)

    Returns:
        HardwareSpecs: Specification of the hardware
    """
    target = ReplayTargets(target)
    match target:
        case ReplayTargets.Mxo4Csv:
            return HardwareSpecs(
                target,
                num_channels=1,
                max_sampling_rate=625e6,
                voltage_max=10.0 if output_open else 5.0,
                voltage_resolution=1e-3,
            )
        case ReplayTargets.PlayerNumpy | ReplayTargets.PlayerSd:
            # Limits of the DensPP Player v2 (Python API: 0 < fs <= 1500 Hz, MCU buffer 2048 samples per channel,
            # the API rejects data with 2048 or more samples), DAC AD5765: 16 bit over +/-5 V
            return HardwareSpecs(
                target,
                num_channels=4,
                max_sampling_rate=1500.0,
                voltage_resolution=10 / 2**16,
                max_samples=2047,
            )
        case ReplayTargets.SoundCard:
            card = TranslatorSoundCard()
            return HardwareSpecs(
                target,
                num_channels=1,
                max_sampling_rate=card.get_sampling_rate,
                voltage_max=card.get_voltage_range[1],
            )


@dataclass
class ReplaySettings:
    """Settings for replaying pre-recorded data on a target hardware (used by ControllerData.do_replay)
    Attributes:
        target (ReplayTargets): Target hardware / export format (strings are converted, e.g. "player_sd")
        translation_value_voltage (float | None): Scaling from data values to output voltage in V
            (None: use the complete output range of the hardware)
        channel_mapping (list[int | None]): Position = DAC channel, value = channel of the data (None: not used)
        output_open (bool): Only for Mxo4Csv: output is open (+/-10V) or 50 Ohm (+/-5V)
        output_dir (Path | None): Folder for exported files (None: current working directory; PlayerNumpy only
            writes its CSV file if a folder is set)

    Example:
        The data is loaded, cut and resampled with the data loader (ControllerData), then replayed.
        For PlayerSd the file data_to_generate_denspp_player.txt is written, one row per sample and
        one column per DAC channel. Here, data channel 0 is output on DAC channel 0 and 2.

        >>> loader = DataLoader(settings_data)
        >>> loader.do_call()
        >>> loader.do_cut()
        >>> loader.do_resample()
        >>> settings = ReplaySettings(
        ...     target=ReplayTargets.PlayerSd,
        ...     translation_value_voltage=0.03,
        ...     channel_mapping=[0, None, 0, None],
        ...     output_dir=Path("runs"),
        ... )
        >>> replayed = loader.do_replay(settings)
    """

    target: ReplayTargets
    translation_value_voltage: float | None = None
    channel_mapping: list[int | None] = field(default_factory=lambda: [0])
    output_open: bool = False
    output_dir: Path | None = None

    def __post_init__(self) -> None:
        self.target = ReplayTargets(self.target)
        # False (old notation) also marks an unused DAC channel
        self.channel_mapping = [None if channel is False else channel for channel in self.channel_mapping]

    @property
    def hardware(self) -> HardwareSpecs:
        """Specification of the output hardware of the target"""
        return hardware_specs(self.target, self.output_open)
