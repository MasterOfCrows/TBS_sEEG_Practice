import matplotlib.pyplot as plt
import numpy as np
import mne
from mne_bids import BIDSPath, read_raw_bids

ch_list = list(range(0,10)) #Select which channels to analyze
subj = "subj" #Select which subject

#Electrode location data
bids_path = BIDSPath(subject= subj,session="postimp",task="ThetaBurstRAWNSP1",datatype="ieeg", run="01",root="location") #place location of BIDS.
raw = read_raw_bids(bids_path)
sEEGs_subj = raw.pick_types(seeg=True, exclude='bads')

sEEGs_subj = sEEGs_subj.copy().pick(ch_list)
_, times = raw[0,:]

sfreq = sEEGs_subj.info['sfreq']
events = []
pulse_events = []
train_events = []
for ann in sEEGs_subj.annotations:
    extras = ann["extras"]
    train_start = ann["onset"]
    train_duration = float(extras["electrical_stimulation_TrainDuration"]) / 1000.0
    pulse_duration = float(extras["electrical_stimulation_PulseDuration"])
    burst_duration = float(extras["electrical_stimulation_BurstDuration"]) / 1000.0
    interburst_interval = float(extras["electrical_stimulation_InterBurstInterval"]) / 1000.0
    burst_freq = float(extras["electrical_stimulation_Frequency_Hz"])
    train_sample = int(train_start * sfreq)
    events.append([train_sample, 0, 1])
    train_events.append(train_start)

    for b in range(5):  
        burst_start = train_start + b * interburst_interval
        for p in range(10):  
            p_start = burst_start + p / burst_freq
            if p_start > train_start + train_duration:
                break
            pulse_sample = int(p_start * sfreq)
            events.append([pulse_sample, 0, 2])
            pulse_events.append(p_start)

events = np.array(events)
events = events[np.argsort(events[:, 0])]
event_id = {"train": 1, "pulse": 2}

epochs = mne.Epochs(
    sEEGs_subj, events, event_id,
    tmin=-1, tmax=1, baseline=(None, 0),
    event_repeated="drop",
    preload=True
)

data = epochs.get_data()

ptp_amplitudes = np.ptp(data, axis=2)
mean_ptp = ptp_amplitudes.mean(axis=0)
std_ptp  = ptp_amplitudes.std(axis=0)
epoch_means = data.mean(axis=2)
epoch_diffs = np.diff(epoch_means, axis=0)
ptp_diffs = np.diff(ptp_amplitudes, axis=0)

plt.figure(figsize=(10, 4))
plt.boxplot(ptp_amplitudes, labels=epochs.ch_names)
plt.ylabel("Peak-to-peak amplitude (mV)")
plt.title("Distribution of peak-to-peak amplitudes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()