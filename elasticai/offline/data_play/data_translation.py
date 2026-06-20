import csv
from logging import Logger, getLogger
from pathlib import Path

import numpy as np
from elasticai.preprocessor import DataTransient

from .output_devices import ReplaySettings, ReplayTargets
from .sound_card import TranslatorSoundCard

FILE_NAME_MXO4 = "output_mox4.csv"
FILE_NAME_PLAYER_CSV = "output_denspp_player.csv"
FILE_NAME_PLAYER_SD = "data_to_generate_denspp_player.txt"


class DataTranslator:
    _logger: Logger
    _settings: ReplaySettings

    def __init__(self, settings: ReplaySettings) -> None:
        """Translate pre-recorded data into the format of the target hardware and replay it.
        translate() only calculates the data, replay() additionally writes the file / plays the signal.

        Args:
            settings (ReplaySettings): Target, scaling and channel mapping

        Raises:
            ValueError: If the channel mapping is longer than the number of DAC channels
        """
        self._logger = getLogger(__name__)
        self._settings = settings
        if len(settings.channel_mapping) > settings.hardware.num_channels:
            self._logger.error("Data channel mapping length exceeds number of DAC channels")
            raise ValueError("Data channel mapping length exceeds number of DAC channels")

    # ========== API METHODS ==========
    def translate(self, data: DataTransient) -> DataTransient:
        """Translate the data into the format of the target hardware (the input is not changed)

        Format of the result (data.data):
            Mxo4Csv:     voltage values, shape (1, num_samples)
            PlayerNumpy: voltage values, shape (num_samples, num_dac_channels)
            PlayerSd:    unsigned 16 bit codes, shape (num_dac_channels, num_samples)
            SoundCard:   audio signal normalized to +/-1, shape (1, num_samples)

        Args:
            data (DataTransient): Data with shape (num_channels, num_samples) or (num_samples,)

        Returns:
            DataTransient: Translated data

        Raises:
            ValueError: If the sampling rate or the number of samples exceeds the limits of the hardware
        """
        hardware = self._settings.hardware
        num_samples = np.atleast_2d(data.data).shape[-1]
        if hardware.max_samples is not None and num_samples > hardware.max_samples:
            message = (
                f"The data has {num_samples} samples, the selected hardware supports "
                f"a maximum of {hardware.max_samples} samples per channel."
            )
            self._logger.critical(message)
            raise ValueError(message)
        if data.sampling_rate > hardware.max_sampling_rate:
            message = (
                f"The sampling rate of {data.sampling_rate} Hz exceeds the maximum "
                f"supported rate of {hardware.max_sampling_rate} Hz for the selected hardware."
            )
            self._logger.critical(message)
            raise ValueError(message)

        voltage = self._map_to_dac_channels(self._scale_and_quantize(np.atleast_2d(data.data)))
        match self._settings.target:
            case ReplayTargets.PlayerNumpy:
                translated = voltage.T.astype(np.float64)
            case ReplayTargets.PlayerSd:
                translated = self._float2int(voltage, hardware.voltage_max)
            case ReplayTargets.SoundCard:
                translated = (voltage / hardware.voltage_max).astype(np.float32)
            case _:
                translated = voltage
        return DataTransient(data=translated, sampling_rate=data.sampling_rate)

    def replay(self, data: DataTransient) -> DataTransient:
        """Translate the data and replay it on the target: write the file (Mxo4Csv, PlayerSd) or play it on
        the sound card. PlayerNumpy returns the data and writes a CSV file (voltage values, 4 columns, readable by
        the Python API of the player) only if output_dir is set.

        Args:
            data (DataTransient): Data with shape (num_channels, num_samples) or (num_samples,)

        Returns:
            DataTransient: Translated data (see translate)
        """
        translated = self.translate(data)
        match self._settings.target:
            case ReplayTargets.Mxo4Csv:
                path = self._get_output_path(FILE_NAME_MXO4)
                with open(path, mode="w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([f"Rate {translated.sampling_rate}"])
                    writer.writerows([value] for value in translated.data[0])
                self._logger.info(f"Data exported for oscilloscope to {path}")
            case ReplayTargets.PlayerNumpy:
                if self._settings.output_dir is not None:
                    path = self._get_output_path(FILE_NAME_PLAYER_CSV)
                    np.savetxt(path, translated.data, fmt="%.6f", delimiter=",")
                    self._logger.info(f"Data exported for the player API to {path}")
            case ReplayTargets.PlayerSd:
                path = self._get_output_path(FILE_NAME_PLAYER_SD)
                np.savetxt(path, translated.data.T, fmt="%d", delimiter=",", newline="\r\n")
                self._logger.info(f"Data exported for SD card to {path}")
            case ReplayTargets.SoundCard:
                sound_card = TranslatorSoundCard()
                sound_card.update_sampling_rate(translated.sampling_rate)
                sound_card.play_data(translated.data[0])
        return translated

    #  ========== INTERNAL METHODS ==========
    def _get_output_path(self, file_name: str) -> Path:
        output_dir = self._settings.output_dir
        path = Path(output_dir) if output_dir is not None else Path(".")
        path.mkdir(parents=True, exist_ok=True)
        return path / file_name

    def _scale_and_quantize(self, data: np.ndarray) -> np.ndarray:
        """Scale the data to volts, limit it to the output range of the hardware and quantize it
        to the voltage resolution of the hardware (if defined)"""
        hardware = self._settings.hardware
        translation_value = self._settings.translation_value_voltage
        if translation_value is None:
            self._logger.info("No translation value is set, using the complete voltage range for scaling")
        else:
            self._logger.info(f"Using translation value for voltage output: {translation_value}")

        data_out = list()
        for channel in data:
            if translation_value is not None:
                scaled_signal = channel * translation_value
            else:
                peak = np.max(np.abs(channel))
                scaled_signal = channel * (hardware.voltage_max / peak) if peak > 0 else channel

            scaled_signal = np.clip(scaled_signal, -hardware.voltage_max, hardware.voltage_max)
            # Quantization: e.g., 3.14159 V / 0.001 (resolution) = 3141.59 -> round -> 3142 -> * 0.001 = 3.142 V
            if hardware.voltage_resolution is not None:
                scaled_signal = (
                    np.round(scaled_signal / hardware.voltage_resolution) * hardware.voltage_resolution
                )
            data_out.append(np.asarray(scaled_signal, dtype=np.float64))

        out = np.array(data_out, dtype=np.float64)
        self._logger.debug(f"Minimal Value: {np.min(out)}, maximal Value: {np.max(out)}")
        return out

    def _map_to_dac_channels(self, data: np.ndarray) -> np.ndarray:
        """Arrange the data according to the channel mapping, shape = (num_dac_channels, num_samples).
        Not linked DAC channels are filled with zeros."""
        data_out = np.zeros((self._settings.hardware.num_channels, data.shape[1]), dtype=data.dtype)
        for dac_channel, data_channel in enumerate(self._settings.channel_mapping):
            if data_channel is None:
                continue
            if data_channel >= data.shape[0]:
                raise ValueError(
                    f"Channel mapping uses data channel {data_channel}, data has {data.shape[0]} channels"
                )
            data_out[dac_channel] = data[data_channel]
        return data_out

    @staticmethod
    def _float2int(voltage: np.ndarray, voltage_max: float) -> np.ndarray:
        """Translate voltage values into unsigned 16 bit codes (-voltage_max -> 0, 0 V -> 2**15)"""
        values = np.clip(np.asarray(voltage, dtype=np.float64), -voltage_max, voltage_max * (1 - 2**-15))
        return (2**15 * (1 + values / voltage_max)).astype(np.uint16)
