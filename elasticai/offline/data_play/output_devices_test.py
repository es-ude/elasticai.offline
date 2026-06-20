import unittest
from pathlib import Path

from .output_devices import HardwareSpecs, ReplaySettings, ReplayTargets, hardware_specs


class TestReplayTargets(unittest.TestCase):
    def test_values(self):
        self.assertEqual(
            [target.value for target in ReplayTargets],
            ["mxo4_csv", "player_numpy", "player_sd", "soundcard"],
        )

    def test_string_is_converted(self):
        self.assertIs(ReplayTargets("player_sd"), ReplayTargets.PlayerSd)

    def test_string_is_case_insensitive(self):
        self.assertIs(ReplayTargets("MXO4_CSV"), ReplayTargets.Mxo4Csv)
        self.assertIs(ReplayTargets("SoundCard"), ReplayTargets.SoundCard)

    def test_device_name(self):
        self.assertEqual(ReplayTargets.Mxo4Csv.device_name, "OscilloscopeMOX4")
        self.assertEqual(ReplayTargets.PlayerNumpy.device_name, "DensPPPlayer")
        self.assertEqual(ReplayTargets.PlayerSd.device_name, "DensPPPlayer")
        self.assertEqual(ReplayTargets.SoundCard.device_name, "SoundCard")

    def test_unknown_target(self):
        with self.assertRaises(ValueError):
            ReplayTargets("DensPPPlayer")


class TestHardwareSpecs(unittest.TestCase):
    def test_mxo4_50ohm(self):
        rslt = hardware_specs(ReplayTargets.Mxo4Csv, output_open=False)
        self.assertIsInstance(rslt, HardwareSpecs)
        self.assertIs(rslt.target, ReplayTargets.Mxo4Csv)
        self.assertEqual(rslt.num_channels, 1)
        self.assertEqual(rslt.voltage_max, 5.0)
        self.assertEqual(rslt.voltage_resolution, 1e-3)

    def test_mxo4_open_output(self):
        self.assertEqual(hardware_specs(ReplayTargets.Mxo4Csv, output_open=True).voltage_max, 10.0)

    def test_player_targets_share_hardware(self):
        for target in [ReplayTargets.PlayerNumpy, ReplayTargets.PlayerSd]:
            with self.subTest(target=target):
                rslt = hardware_specs(target)
                self.assertIs(rslt.target, target)
                self.assertEqual(rslt.device_name, "DensPPPlayer")
                self.assertEqual(rslt.num_channels, 4)
                self.assertEqual(rslt.max_sampling_rate, 1500.0)
                self.assertEqual(rslt.max_samples, 2047)
                self.assertEqual(rslt.voltage_max, 5.0)
                self.assertEqual(rslt.voltage_resolution, 10 / 2**16)

    def test_soundcard(self):
        rslt = hardware_specs(ReplayTargets.SoundCard)
        self.assertEqual(rslt.num_channels, 1)
        self.assertEqual(rslt.max_sampling_rate, 44100)
        self.assertEqual(rslt.voltage_max, 1.5)
        self.assertIsNone(rslt.voltage_resolution)
        self.assertIsNone(rslt.max_samples)


class TestReplaySettings(unittest.TestCase):
    def test_defaults(self):
        rslt = ReplaySettings(target=ReplayTargets.PlayerNumpy)
        self.assertIsNone(rslt.translation_value_voltage)
        self.assertEqual(rslt.channel_mapping, [0])
        self.assertFalse(rslt.output_open)
        self.assertIsNone(rslt.output_dir)

    def test_target_string_is_converted(self):
        self.assertIs(ReplaySettings(target="Player_SD").target, ReplayTargets.PlayerSd)  # ty: ignore[invalid-argument-type]

    def test_unknown_target_string(self):
        with self.assertRaises(ValueError):
            ReplaySettings(target="DensPPPlayer")  # ty: ignore[invalid-argument-type]

    def test_false_marks_unused_channel(self):
        rslt = ReplaySettings(target=ReplayTargets.PlayerNumpy, channel_mapping=[0, False, 1, None])  # ty: ignore[invalid-argument-type]
        self.assertEqual(rslt.channel_mapping, [0, None, 1, None])

    def test_hardware_depends_on_output_open(self):
        settings = ReplaySettings(target=ReplayTargets.Mxo4Csv, output_open=True, output_dir=Path("x"))
        self.assertEqual(settings.hardware.voltage_max, 10.0)


if __name__ == "__main__":
    unittest.main()
