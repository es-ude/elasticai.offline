import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from elasticai.preprocessor import DataTransient

from . import data_translation as data_translation_module
from .data_translation import FILE_NAME_MXO4, FILE_NAME_PLAYER_CSV, FILE_NAME_PLAYER_SD, DataTranslator
from .output_devices import ReplaySettings, ReplayTargets

DAC_STEP = 10 / 2**16  # quantization step of the player DAC


def build_translator(
    target: ReplayTargets, translation_value_voltage: float | None = 1.0, **kwargs
) -> DataTranslator:
    return DataTranslator(
        ReplaySettings(target=target, translation_value_voltage=translation_value_voltage, **kwargs)
    )


def transient(data: list | np.ndarray, sampling_rate: float = 1000.0) -> DataTransient:
    return DataTransient(data=np.array(data, dtype=np.float64), sampling_rate=sampling_rate)


class TestBasics(unittest.TestCase):
    def test_mapping_too_long(self):
        with self.assertRaisesRegex(ValueError, "exceeds number of DAC channels"):
            build_translator(ReplayTargets.Mxo4Csv, channel_mapping=[0, 1])

    def test_sampling_rate_too_high(self):
        dut = build_translator(ReplayTargets.PlayerNumpy)
        with self.assertRaisesRegex(ValueError, "exceeds the maximum"):
            dut.translate(transient([[0.0, 1.0]], sampling_rate=2e6))

    def test_too_many_samples(self):
        dut = build_translator(ReplayTargets.PlayerNumpy)
        with self.assertRaisesRegex(ValueError, "maximum of 2047 samples"):
            dut.translate(transient(np.zeros((1, 2048))))

    def test_maximum_number_of_samples(self):
        rslt = build_translator(ReplayTargets.PlayerNumpy).translate(transient(np.zeros((1, 2047))))
        self.assertEqual(rslt.data.shape, (2047, 4))

    def test_player_sampling_rate_limit(self):
        dut = build_translator(ReplayTargets.PlayerNumpy)
        self.assertEqual(
            dut.translate(transient([[0.0, 1.0]], sampling_rate=1500.0)).sampling_rate, 1500.0
        )
        with self.assertRaisesRegex(ValueError, "exceeds the maximum"):
            dut.translate(transient([[0.0, 1.0]], sampling_rate=1501.0))

    def test_input_is_not_changed(self):
        data = transient([[1.0, -1.0, 0.5]])
        original = data.data.copy()
        build_translator(ReplayTargets.PlayerNumpy, translation_value_voltage=2.0).translate(data)
        np.testing.assert_array_equal(data.data, original)

    def test_translate_is_repeatable(self):
        dut = build_translator(ReplayTargets.PlayerNumpy, translation_value_voltage=2.0)
        data = transient([[1.0, -1.0, 0.5]])
        np.testing.assert_array_equal(dut.translate(data).data, dut.translate(data).data)

    def test_one_dimensional_data(self):
        rslt = build_translator(ReplayTargets.PlayerNumpy).translate(transient([1.0, 2.0, 3.0]))
        self.assertEqual(rslt.data.shape, (3, 4))

    def test_sampling_rate_is_kept(self):
        rslt = build_translator(ReplayTargets.PlayerNumpy).translate(
            transient([[1.0]], sampling_rate=250.0)
        )
        self.assertEqual(rslt.sampling_rate, 250.0)


class TestScaling(unittest.TestCase):
    """Scaling and limiting to the output voltage (tested with the Mxo4Csv target, 1 channel)"""

    data = [[-2.0, -1.0, 0.0, 1.0, 2.0]]

    def translate(self, translation_value_voltage: float | None, output_open: bool) -> np.ndarray:
        dut = build_translator(
            ReplayTargets.Mxo4Csv,
            translation_value_voltage=translation_value_voltage,
            output_open=output_open,
        )
        return dut.translate(transient(self.data)).data[0]

    def test_use_maxrange(self):
        np.testing.assert_array_almost_equal(self.translate(None, True), [-10.0, -5.0, 0.0, 5.0, 10.0])

    def test_use_maxrange_50ohm(self):
        np.testing.assert_array_almost_equal(self.translate(None, False), [-5.0, -2.5, 0.0, 2.5, 5.0])

    def test_maxrange_with_zero_signal(self):
        dut = build_translator(ReplayTargets.Mxo4Csv, translation_value_voltage=None)
        np.testing.assert_array_equal(dut.translate(transient([[0.0, 0.0]])).data, [[0.0, 0.0]])

    def test_translation_value_voltage(self):
        np.testing.assert_array_almost_equal(self.translate(0.5, True), [-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_limit_to_output_range(self):
        np.testing.assert_array_almost_equal(self.translate(10.0, False), [-5.0, -5.0, 0.0, 5.0, 5.0])

    def test_quantization(self):
        dut = build_translator(ReplayTargets.Mxo4Csv, translation_value_voltage=1.0)
        rslt = dut.translate(transient([[0.2504, -0.2506]])).data[0]
        np.testing.assert_array_almost_equal(rslt, [0.25, -0.251], decimal=3)

    def test_player_quantization_is_dac_step(self):
        dut = build_translator(ReplayTargets.PlayerNumpy, channel_mapping=[0])
        rslt = dut.translate(transient([[0.1, -0.1, 4.9999]])).data[:, 0]
        step = 10 / 2**16
        np.testing.assert_allclose(rslt / step, np.round(rslt / step), atol=1e-9)
        self.assertEqual(rslt.dtype, np.float64)

    def test_soundcard_has_no_quantization(self):
        dut = build_translator(ReplayTargets.SoundCard, translation_value_voltage=1.0)
        rslt = dut.translate(transient([[0.123456]])).data
        self.assertAlmostEqual(float(rslt[0, 0]) * 1.5, 0.123456, places=6)


class TestChannelMapping(unittest.TestCase):
    data = [[1.0, 1.0], [2.0, 2.0]]

    def test_mapping_selects_and_pads(self):
        dut = build_translator(ReplayTargets.PlayerNumpy, channel_mapping=[1, None, 0, None])
        rslt = dut.translate(transient(self.data)).data  # shape (samples, dac channels)
        np.testing.assert_allclose(
            rslt.T, [[2.0, 2.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]], atol=DAC_STEP
        )

    def test_data_channel_does_not_exist(self):
        dut = build_translator(ReplayTargets.PlayerNumpy, channel_mapping=[2])
        with self.assertRaisesRegex(ValueError, "data channel 2"):
            dut.translate(transient(self.data))


class TestTargetMxo4Csv(unittest.TestCase):
    def test_translate(self):
        dut = build_translator(ReplayTargets.Mxo4Csv, output_open=True)
        rslt = dut.translate(transient([[1.0, 2.0, 3.0]]))
        self.assertEqual(rslt.data.shape, (1, 3))

    def test_csv_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dut = build_translator(ReplayTargets.Mxo4Csv, output_open=True, output_dir=Path(tmpdir))
            dut.replay(transient([[-2.0, -1.0, 0.0, 1.0, 2.0]], sampling_rate=500.0))
            lines = (Path(tmpdir) / FILE_NAME_MXO4).read_text().splitlines()

        self.assertEqual(lines[0], "Rate 500.0")
        np.testing.assert_array_almost_equal(
            [float(line) for line in lines[1:]], [-2.0, -1.0, 0.0, 1.0, 2.0]
        )

    def test_translate_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            build_translator(ReplayTargets.Mxo4Csv, output_dir=Path(tmpdir)).translate(transient([[1.0]]))
            self.assertEqual(list(Path(tmpdir).iterdir()), [])


class TestTargetPlayerNumpy(unittest.TestCase):
    def test_shape_and_values(self):
        data = [[0.5, 1.0, -1.0], [2.0, 2.0, 2.0]]
        dut = build_translator(ReplayTargets.PlayerNumpy, channel_mapping=[1, 0, None, None])
        rslt = dut.translate(transient(data)).data

        self.assertEqual(rslt.shape, (3, 4))
        self.assertEqual(rslt.dtype, np.float64)
        np.testing.assert_allclose(rslt[:, 0], [2.0, 2.0, 2.0], atol=DAC_STEP)
        np.testing.assert_allclose(rslt[:, 1], [0.5, 1.0, -1.0], atol=DAC_STEP)
        np.testing.assert_array_equal(rslt[:, 2:], np.zeros((3, 2)))

    def test_csv_file_with_output_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dut = build_translator(
                ReplayTargets.PlayerNumpy, channel_mapping=[0, None, 1, None], output_dir=Path(tmpdir)
            )
            rslt = dut.replay(transient([[0.5, -0.25, 1.0], [1.0, 2.0, 3.0]]))
            loaded = np.genfromtxt(Path(tmpdir) / FILE_NAME_PLAYER_CSV, delimiter=",")

        self.assertEqual(loaded.shape, (3, 4))  # one row per sample, 4 columns as the player API expects
        np.testing.assert_array_almost_equal(loaded, rslt.data, decimal=5)

    def test_no_file_without_output_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            current = os.getcwd()
            os.chdir(tmpdir)
            try:
                build_translator(ReplayTargets.PlayerNumpy).replay(transient([[1.0, 1.0]]))
                self.assertEqual(list(Path(tmpdir).iterdir()), [])
            finally:
                os.chdir(current)


class TestTargetPlayerSd(unittest.TestCase):
    def test_float2int_codes(self):
        rslt = DataTranslator._float2int(np.array([[-5.0, 0.0, 2.5, 5.0, 7.0, -7.0]]), voltage_max=5.0)
        # -5 V -> 0, 0 V -> 2**15, 2.5 V -> 3/4 range, +5 V and above -> full scale, below -5 V -> 0
        np.testing.assert_array_equal(rslt[0], [0, 32768, 49152, 65535, 65535, 0])
        self.assertEqual(rslt.dtype, np.uint16)

    def test_translate_codes(self):
        dut = build_translator(ReplayTargets.PlayerSd, channel_mapping=[0, None, 1, None])
        rslt = dut.translate(transient([[-5.0, 0.0, 5.0], [0.0, 0.0, 0.0]])).data
        self.assertEqual(rslt.dtype, np.uint16)
        self.assertEqual(rslt.shape, (4, 3))
        np.testing.assert_array_equal(rslt[0], [0, 32768, 65535])
        np.testing.assert_array_equal(rslt[1:], np.full((3, 3), 32768))

    def test_text_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dut = build_translator(
                ReplayTargets.PlayerSd, channel_mapping=[0, None, 1, None], output_dir=Path(tmpdir)
            )
            dut.replay(transient([[-5.0, 0.0, 5.0], [0.0, 0.0, 0.0]]))
            path = Path(tmpdir) / FILE_NAME_PLAYER_SD
            self.assertEqual(path.suffix, ".txt")
            content = path.read_bytes().decode()

        rows = content.split("\r\n")
        self.assertEqual(rows[-1], "")  # file ends with line break
        codes = [[int(value) for value in row.split(",")] for row in rows[:-1]]
        # one row per sample, one column per DAC channel (channel 1 and 3 not used -> 0 V -> 2**15)
        self.assertEqual(
            codes, [[0, 32768, 32768, 32768], [32768, 32768, 32768, 32768], [65535, 32768, 32768, 32768]]
        )

    def test_output_dir_is_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target_dir = Path(tmpdir) / "sub" / "dir"
            build_translator(ReplayTargets.PlayerSd, output_dir=target_dir).replay(
                transient([[1.0, 1.0, 1.0]])
            )
            self.assertTrue((target_dir / FILE_NAME_PLAYER_SD).exists())


class TestTargetSoundCard(unittest.TestCase):
    def test_normalized_signal(self):
        dut = build_translator(ReplayTargets.SoundCard)
        rslt = dut.translate(transient([[-1.5, -0.75, 0.0, 0.75, 1.5]])).data

        self.assertEqual(rslt.shape, (1, 5))
        self.assertEqual(rslt.dtype, np.float32)
        np.testing.assert_array_almost_equal(rslt[0], [-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_limited_to_full_scale(self):
        rslt = build_translator(ReplayTargets.SoundCard).translate(transient([[-10.0, 10.0]])).data
        np.testing.assert_array_almost_equal(rslt[0], [-1.0, 1.0])

    def test_maximum_rate(self):
        with self.assertRaisesRegex(ValueError, "exceeds the maximum"):
            build_translator(ReplayTargets.SoundCard).translate(
                transient([[1.0]], sampling_rate=100_000.0)
            )

    @patch.object(data_translation_module, "TranslatorSoundCard")
    def test_replay_plays_signal(self, mock_sound_card):
        build_translator(ReplayTargets.SoundCard).replay(transient([[0.0, 1.5]], sampling_rate=1000.0))

        card = mock_sound_card.return_value
        card.update_sampling_rate.assert_called_once_with(1000.0)
        card.play_data.assert_called_once()
        np.testing.assert_array_almost_equal(card.play_data.call_args.args[0], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
