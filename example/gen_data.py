from pathlib import Path

from elasticai.offline.data_play import ReplaySettings, ReplayTargets
from elasticai.offline.data_call import SettingsData
from elasticai.offline.template.call_data import DataLoader

if __name__ == "__main__":
    settings_data = SettingsData(
        pipeline="PipelineV0",
        do_merge=False,
        path="",
        data_set="synthetic_sine",
        data_case=0,
        data_point=0,
        ch_sel=[],
        fs_resample=1000,
        t_range_sec=[0.5, 1.5],
        do_mapping=False,
        is_mapping_str=False,
    )
    settings_replay = ReplaySettings(
        target=ReplayTargets.SoundCard,
        translation_value_voltage=1000,
        channel_mapping=[0],
        output_dir=Path("runs"),
    )

    loader = DataLoader(settings_data)
    loader.do_call()
    loader.do_cut()
    loader.do_resample()
    loader.do_replay(settings_replay)
