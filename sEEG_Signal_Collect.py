import os
import re
import gc
from collections import defaultdict
import matplotlib.pyplot as plt
import mne
from mne_bids import BIDSPath, read_raw_bids

bids_path = BIDSPath(
    subject="5o1r",
    session="postimp",
    task="ThetaBurstRAWNSP1",
    datatype="ieeg",
    run="01",
    root="location" #write in location of bids files
)

results_dir = "dropoff" #rename to location for images
os.makedirs(results_dir, exist_ok=True)

tmin, tmax = -0.1, 0.5
baseline = (None, 0)
event_repeated = "drop"

print("Loading metadata (no preload)...")
raw = read_raw_bids(bids_path)

events, event_id = mne.events_from_annotations(raw)
print(f"Found {len(events)} events and event_id keys: {list(event_id.keys())}")


seeg_picks = mne.pick_types(raw.info, seeg=True, exclude="bads")
ch_names_all = [raw.ch_names[i] for i in seeg_picks]
print(f"Found {len(ch_names_all)} sEEG channels (excluding bads).")


groups = defaultdict(list)
pattern = re.compile(r"^([A-Za-z]+[a-zA-Z]*?)(\d+)$")

for ch in ch_names_all:
    m = pattern.match(ch)
    if m:
        prefix = m.group(1)
        groups[prefix].append(ch)
    else:
        m2 = re.match(r"^([A-Za-z]+)(.*)$", ch)
        if m2:
            groups[m2.group(1)].append(ch)
        else:
            groups["UNKNOWN"].append(ch)

def numeric_sort_key(name):
    num_match = re.search(r"(\d+)", name)
    return int(num_match.group(1)) if num_match else -1

for pref in list(groups.keys()):
    groups[pref].sort(key=numeric_sort_key)

groups = {k: v for k, v in groups.items() if len(v) >= 2}

print(f"Will process {len(groups)} groups (shafts) for this subject.")

for i, (prefix, ch_list) in enumerate(sorted(groups.items())):
    print(f"\n[{i+1}/{len(groups)}] Processing group '{prefix}' with {len(ch_list)} contacts.")
    print("  contacts:", ch_list)

    raw_subset = raw.copy().pick_channels(ch_list, ordered=True)

    try:
        epochs = mne.Epochs(
            raw_subset,
            events,
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            event_repeated=event_repeated,
            preload=True,      
            reject_by_annotation=True  
        )
        epochs.apply_function(lambda x: x / 10, picks='seeg')
    except Exception as e:
        print(f"  Failed to create epochs for group {prefix}: {e}")
        del raw_subset
        gc.collect()
        continue

    if len(epochs) == 0:
        print(f"  No epochs left after rejection for {prefix}. Skipping.")
        del epochs, raw_subset
        gc.collect()
        continue

    evoked = epochs.average()

    first_ch, last_ch = ch_list[0], ch_list[-1]
    safe_prefix = f"{first_ch}-{last_ch}"
    filename = os.path.join(results_dir, f"{safe_prefix}_evoked.png")

    try:
        fig = evoked.plot(gfp=True, spatial_colors=True, show=False)
        fig.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {filename}")
    except Exception as e:
        print(f"  Failed to plot/save evoked for {prefix}: {e}")

    del evoked, epochs, raw_subset
    gc.collect()

print("\nComplete.")