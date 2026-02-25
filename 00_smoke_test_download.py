import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf

# 先用 1 个受试者 + 1 个 run 做最小测试
subject = 1
runs = [4]  # 想象左/右拳（motor imagery）

# 自动从 PhysioNet 下载 EEG 数据（首次会慢一点）
fnames = eegbci.load_data(subject, runs)

raw = read_raw_edf(fnames[0], preload=True, verbose=False)
eegbci.standardize(raw)
raw.set_montage("standard_1005", on_missing="ignore")

print("Loaded file:", fnames[0])
print("Number of channels:", len(raw.ch_names))
print("Sampling rate:", raw.info["sfreq"])
print("Duration (seconds):", raw.times[-1])
print("First annotations:", raw.annotations[:5])
