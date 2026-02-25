import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf

# 先只用一个受试者、一个 run，确保每一步都稳定
subject = 1
runs = [4]  # motor imagery: left vs right fist (imagined)

# 1) 下载并读取
fnames = eegbci.load_data(subject, runs)
raw = read_raw_edf(fnames[0], preload=True, verbose=False)
eegbci.standardize(raw)
raw.set_montage("standard_1005", on_missing="ignore")

print("Loaded:", fnames[0])
print("sfreq:", raw.info["sfreq"], "channels:", len(raw.ch_names))

# 2) 预处理：带通滤波 8-30Hz（mu+beta）
raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)

# 3) 从 annotations 里提取事件：T1=左手想象，T2=右手想象；T0=休息（我们先不做）
events, event_id = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))
print("Event counts:", {k: (events[:, 2] == v).sum() for k, v in event_id.items()})

# 4) 切 epoch：围绕 cue 切一段（先切 -1 到 4 秒）
tmin, tmax = -1.0, 4.0
picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, meg=False, exclude="bads")

epochs = mne.Epochs(
    raw,
    events,
    event_id=event_id,
    tmin=tmin,
    tmax=tmax,
    picks=picks,
    baseline=None,
    preload=True,
    verbose=False
)

print("Epochs shape:", epochs.get_data().shape)  # (n_epochs, n_channels, n_times)

# 5) 为后续特征提取准备：选取更稳定的时间窗（1-2秒）
epochs_train = epochs.copy().crop(tmin=1.0, tmax=2.0)
print("Epochs_train shape:", epochs_train.get_data().shape)
