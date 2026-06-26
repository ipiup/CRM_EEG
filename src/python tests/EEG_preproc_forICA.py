# EEG data (xdf) loading and preprocessing with MNE-Python for the CRM dataset for the ICA cluster analysis

# libraries
import mne
from mnelab.io import read_raw
mne.set_log_level('WARNING')
from mne_icalabel import label_components

# files and stuff
data_dir = "path/to/data/directory"
participants = [f"sub-{i:02d}" for i in range(1, 13)]   

channel_names = {
    "A1":       "Fp1",
    "A2":       "AF7",
    "A3":       "AF3",
    "A4":       "F1",
    "A5":       "F3",
    "A6":       "F5",
    "A7":       "F7",
    "A8":       "FT7",
    "A9":      "FC5",
    "A10":      "FC3",
    "A11":      "FC1",
    "A12":      "C1",
    "A13":      "C3",
    "A14":      "C5",
    "A15":      "T7",
    "A16":      "TP7",
    "A17":      "CP5",
    "A18":      "CP3",
    "A19":      "CP1",
    "A20":      "P1",
    "A21":      "P3",
    "A22":      "P5",
    "A23":      "P7",
    "A24":      "P9",
    "A25":      "PO7",
    "A26":      "PO3",
    "A27":      "O1",
    "A28":      "Iz",
    "A29":      "Oz",
    "A30":      "POz",
    "A31":      "Pz",
    "A32":      "CPz",
    "B1":       "Fpz",
    "B2":       "Fp2",
    "B3":       "AF8",
    "B4":       "AF4",
    "B5":       "AFz",
    "B6":       "Fz",
    "B7":       "F2",
    "B8":       "F4",
    "B9":       "F6",
    "B10":      "F8",
    "B11":      "FT8",
    "B12":      "FC6",
    "B13":      "FC4",
    "B14":      "FC2",
    "B15":      "FCz",
    "B16":      "Cz",
    "B17":      "C2",
    "B18":      "C4",
    "B19":      "C6",
    "B20":      "T8",
    "B21":      "TP8",
    "B22":      "CP6",
    "B23":      "CP4",
    "B24":      "CP2",
    "B25":      "P2",
    "B26":      "P4",
    "B27":      "P6",
    "B28":      "P8",
    "B29":      "P10",
    "B30":      "PO8",
    "B31":      "PO4",
    "B32":      "O2"}

# ---------------
### loop on all participants
for participant in participants:
    print(f"Processing participant {participant}...")
    p_name = f"{data_dir}/sub-{participant:02d}/eeg/sub-{participant:02d}_task-CRM_eeg.xdf"

# Load xdf
    p_raw =  read_raw(
    p_name,
    stream_ids=[1],
    marker_ids=[2],
    prefix_markers=False,
    fs_new=None,
    gap_threshold=0.0,
    preload=True
    )
#Rename channels
    p_raw.rename_channels(channel_names)
#Set montage
    p_raw.set_montage("biosemi64")
#Rereference average
    p_raw.set_eeg_reference("average")
#Filters (4 20)
    p_raw.filter(4,20)

# Resample 512 Hz
    p_raw.resample(sfreq = 512)

# Clean channels : remove and interpolate bad channels
    p_raw.info["bads"] = mne.preprocessing.find_bad_channels_maxwell(p_raw, cross_talk=None, calibration=None)
    p_raw.interpolate_bads()
# ICA decomposition and labeling with ICLabel

# Reconstruct raw data by excluding non-brain components and plot the reconstructed data

# Save the reconstructed data for later use in the ICA cluster analysis

# ---------------