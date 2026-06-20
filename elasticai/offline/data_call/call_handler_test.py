from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np

from elasticai.offline.data_call.call_handler import SettingsData
from elasticai.offline.data_play import ReplaySettings, ReplayTargets
from elasticai.offline.template.call_data import DataLoader
from elasticai.offline.template.call_data_dummy import DataLoaderTest

test_settings = SettingsData(
    pipeline="PipelineV0",
    do_merge=False,
    path="data",
    data_set="test_1d",
    data_case=0,
    data_point=0,
    t_range_sec=[0],
    ch_sel=[],
    fs_resample=100e3,
    do_mapping=True,
    is_mapping_str=False,
)


# --- Info: Function have to start with test_*
class TestCallHandler(TestCase):
    def test_dataloader_1d_get_data(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_1d"

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        data = dut.get_data()
        chck = data.data_type == "Test_1d" and data.data_raw.shape == (1, 20000)
        self.assertTrue(chck)

    def test_dataloader_1d_get_data_args(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_args"

        dut = DataLoaderTest(settings=settings)
        stimulus = np.random.default_rng(42).standard_normal(250)
        fs = 250.0
        dut.do_call(fs, stimulus)
        data0 = dut.get_data()
        rslt = data0.data_raw.flatten()
        assert fs == data0.fs_orig
        np.testing.assert_almost_equal(rslt, stimulus, decimal=7)

    def test_dataloader_1d_meta(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_1d"

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        try:
            dut.output_meta()
        except:
            self.assertFalse(False)
        else:
            self.assertTrue(True)

    def test_dataloader_1d_upsampling(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_1d"
        settings.fs_resample = 20e3

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_resample()
        data = dut.get_data()
        chck = data.data_raw.shape == (1, 20000) and data.time_end == 1.0
        self.assertTrue(chck)

    def test_dataloader_1d_cutting(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_1d"
        settings.t_range_sec = [0.5, 0.8]

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_cut()
        data = dut.get_data()
        chck = data.data_raw.shape == (1, 6000) and data.time_end == 0.3
        self.assertTrue(chck)

    def test_dataloader_1d_cutting_resampling(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_1d"
        settings.fs_resample = 20e3
        settings.t_range_sec = [0.5, 0.8]

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_resample()
        dut.do_cut()
        data = dut.get_data()
        chck = data.data_raw.shape == (1, 6000) and data.time_end == 0.3
        self.assertTrue(chck)

    def test_dataloader_2d_get_data(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_2d"

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        data = dut.get_data()
        chck = data.data_type == "Test_2d" and data.data_raw.shape == (4, 20000)
        self.assertTrue(chck)

    def test_dataloader_2d_meta(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_2d"

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        try:
            dut.output_meta()
        except:
            self.assertFalse(False)
        else:
            self.assertTrue(True)

    def test_dataloader_2d_upsampling(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_2d"
        settings.fs_resample = 20e3

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_resample()
        data = dut.get_data()
        chck = data.data_raw.shape == (4, 20000) and data.time_end == 1.0
        self.assertTrue(chck)

    def test_dataloader_2d_cutting(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_2d"
        settings.t_range_sec = [0.5, 0.8]

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_cut()
        data = dut.get_data()
        chck = data.data_raw.shape == (4, 6000) and data.time_end == 0.3
        self.assertTrue(chck)

    def test_dataloader_2d_cutting_resampling(self):
        settings = deepcopy(test_settings)
        settings.data_set = "test_2d"
        settings.fs_resample = 20e3
        settings.t_range_sec = [0.5, 0.8]

        dut = DataLoaderTest(settings=settings)
        dut.do_call()
        dut.do_resample()
        dut.do_cut()
        data = dut.get_data()
        chck = data.data_raw.shape == (4, 6000) and data.time_end == 0.3
        self.assertTrue(chck)


class TestReplay(TestCase):
    """do_replay with the synthetic sine wave (2 s at 1 kHz, amplitude 1)"""

    @staticmethod
    def build_loader(**kwargs) -> DataLoader:
        settings = SettingsData(
            pipeline="PipelineV0",
            do_merge=False,
            path="",
            data_set="synthetic_sine",
            data_case=0,
            data_point=0,
            t_range_sec=[0.5, 1.0],
            ch_sel=[],
            fs_resample=1000,
            do_mapping=False,
            is_mapping_str=False,
        )
        for key, value in kwargs.items():
            setattr(settings, key, value)
        dut = DataLoader(settings)
        dut.do_call()
        return dut

    def test_replay_player_numpy(self):
        dut = self.build_loader()
        dut.do_cut()
        rslt = dut.do_replay(ReplaySettings(ReplayTargets.PlayerNumpy, translation_value_voltage=0.5))

        self.assertEqual(rslt.data.shape, (500, 4))
        self.assertEqual(rslt.sampling_rate, 1000.0)
        np.testing.assert_array_equal(rslt.data[:, 1:], np.zeros((500, 3)))
        self.assertAlmostEqual(float(np.max(np.abs(rslt.data[:, 0]))), 0.5, places=2)

    def test_replay_does_not_change_loaded_data(self):
        dut = self.build_loader()
        dut.do_cut()
        before = dut.get_data().data_raw.copy()
        settings = ReplaySettings(ReplayTargets.PlayerNumpy, translation_value_voltage=0.5)
        dut.do_replay(settings)
        dut.do_replay(settings)
        np.testing.assert_array_equal(dut.get_data().data_raw, before)

    def test_replay_with_resampling_uses_resampled_rate(self):
        dut = self.build_loader(fs_resample=500)
        dut.do_cut()
        dut.do_resample()
        rslt = dut.do_replay(ReplaySettings(ReplayTargets.PlayerNumpy))
        self.assertEqual(rslt.sampling_rate, 500)

    def test_replay_player_sd_file(self):
        with TemporaryDirectory() as tmpdir:
            dut = self.build_loader()
            dut.do_cut()
            dut.do_replay(
                ReplaySettings(
                    ReplayTargets.PlayerSd, translation_value_voltage=0.5, output_dir=Path(tmpdir)
                )
            )
            lines = (Path(tmpdir) / "data_to_generate_denspp_player.txt").read_text().splitlines()
        self.assertEqual(len(lines), 500)
        self.assertEqual(len(lines[0].split(",")), 4)

    def test_replay_max_sampling_rate(self):
        dut = self.build_loader(fs_resample=100_000)
        dut.do_resample()
        with self.assertRaisesRegex(ValueError, "exceeds the maximum"):
            dut.do_replay(ReplaySettings(ReplayTargets.SoundCard))


if __name__ == "__main__":
    main()
