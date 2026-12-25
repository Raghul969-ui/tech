from __future__ import annotations

import numpy as np
import pandas as pd
import soundfile as sf

from pulmoscope.core.faults import FAULT_NAMES, generate_fault_dataset


def test_controlled_fault_dataset_keeps_respiratory_and_fault_targets_separate(tmp_path):
    source=tmp_path/"icbhi"; sr=16000
    t=np.arange(sr*2)/sr
    samples=0.12*np.sin(2*np.pi*250*t)
    source.mkdir(parents=True)
    stem="101_1b1_Al_sc_Meditron"
    sf.write(source/f"{stem}.wav",samples,sr)
    (source/f"{stem}.txt").write_text("0.0 2.0 1 0\n",encoding="utf-8")
    result=generate_fault_dataset(source,tmp_path/"faults",max_cycles=1)
    frame=pd.read_csv(result["dataset_csv"])
    assert set(frame["fault_label"])==set(FAULT_NAMES)
    assert set(frame["respiratory_label"])=={"CRACKLES"}
    assert set(frame["patient_id"].astype(str))=={"101"}
    assert set(frame["recording_id"]) and set(frame["fault_severity"])-{"none","moderate"}==set()
    assert frame["is_synthetic"].sum()==len(FAULT_NAMES)-1
    assert all(__import__("pathlib").Path(path).is_file() for path in frame["transformed_audio_path"])
    assert all(__import__("pathlib").Path(path).is_file() for path in frame["original_audio_path"])
    assert frame["transformation_parameters"].notna().all()
    assert "fault_clipping_percentage" in frame
