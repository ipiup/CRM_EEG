## Speech Decoding on CRM

##-- Libraries --
from pathlib import Path
import mne
import glob
import numpy as np
from pyprep.prep_pipeline import PrepPipeline
from mne.preprocessing import ICA
from mne_icalabel import label_components
import matplotlib.pyplot as plt


## -- global -- a deplacer dans un fichier settings.txt
ses = 'ses1'
verbose= True
reref = 'avg' # reref = 'avg' ou 'REST'
line_freq = 50
montage = mne.channels.make_standard_montage('biosemi64')
hp_freq = 40
lp_freq = 1
ica_method           = 'infomax'
ica_fit_params       = dict(extended=True)
ica_max_iter         = 'auto'
random_state         = 42


## -- Functions -- 

def splitcondition(input_file, event):
        raw = mne.io.read_raw_fif(input_file, preload=True, verbose=verbose)
        annotations = raw.annotations
        start_event = annotations.onset[annotations.description == f"Start_{event}"][0]
        end_events = [ann['onset'] for ann in annotations if f'End_{event}' in ann['description']]
        end_event = end_events[-1] if end_events else None
        raw_task = raw.copy().crop(tmin=start_event, tmax=end_event)



def preprocess(ID, ses, task, input_file, output_file, reref):
    log = {
        "subject_id":          ID,
        "session_id":          ses,
        "task_name":           task,
        "input_file":          str(input_file),
        "prep_bad_channels":   [],
        "ica_n_excluded":      0,
        "ica_excluded_idx":    [],
        "ica_excluded_labels": [],
        "ica_rms_delta_uv":    None
    }

    file_stem = output_file.stem
    log_path = output_file.parent / f"{file_stem}_log.txt"

    raw = mne.io.read_raw_fif(input_file, preload=True, verbose=verbose)
    raw._data *= 1e-6  # BioSemi uV -> V
    print(f"Loaded shape={raw.get_data().shape} sfreq={raw.info['sfreq']} Hz")

    # -- Rereference --
    if reref == 'avg':
        raw.set_eeg_reference(ref_channels="average")
    elif reref == 'REST':
        sphere = mne.make_sphere_model('auto', 'auto', raw.info)
        src = mne.setup_volume_source_space(sphere=sphere, exclude=30.0, pos=5.0)
        forward = mne.make_forward_solution(raw.info, trans=None, src=src, bem=sphere)
        raw.set_eeg_reference('REST', forward=forward, verbose=verbose)
    else:
        raise ValueError("Invalid reref method. Use 'avg' or 'REST'")
    
    print(f"{reref} reference applied")

    # -- PREP pipeline (Bigdely-Shamlo et al., 2015) --
    prep_params = {
        'ref_chs': 'eeg',
        'reref_chs': 'eeg',
        'line_freqs': np.array([line_freq]),
    }
    
    prep_pipeline = PrepPipeline(raw, prep_params, montage)
    prep_pipeline.fit()
    raw = prep_pipeline.raw.copy()
    log["prep_bad_channels"] = list(raw.info["bads"])

    print(f'Bad channels: {raw.info["bads"]}')

    # -- Bandpass filter --
    raw.filter(l_freq=lp_freq, h_freq=hp_freq, verbose=verbose)
    print(f'Bandpass filter applied ({lp_freq}-{hp_freq} Hz)')

    # -- ICA --
    raw_before_ica = raw.copy()
    raw_ica = raw.copy()
    picks_ica = mne.pick_types(raw_ica.info, eeg=True, exclude='bads')

    ica_obj = ICA(
        method=ica_method,
        max_iter=ica_max_iter,
        random_state=random_state,
        fit_params=ica_fit_params,
    )
    ica_obj.fit(raw_ica, picks=picks_ica, verbose=verbose)

    # -- IC label -- 
    ic_labels = label_components(raw_ica, ica_obj, method='iclabel')
    labels = ic_labels['labels']
    exclude_idx = [
        idx for idx, label in enumerate(labels)
        if label not in ['brain', 'other', 'muscle artifact', 'line noise']
    ]
    ica_obj.exclude = exclude_idx
    excluded_labels = [labels[i] for i in exclude_idx]
    print(f'ICA: excluding {len(exclude_idx)} component(s) -> {list(zip(exclude_idx, excluded_labels))}')

    # -- output  --
    figs = ica_obj.plot_components(show=False)
    output_p = output_folder / ID 
    outout_p_plot = output_p / "plot"
    outout_p_plot.mkdir(parents=True, exist_ok=True)

    if not isinstance(figs, list):
        figs = [figs]
    for page, fig in enumerate(figs):
        suffix = f"_p{page + 1}" if len(figs) > 1 else ""
        output_file = output_p /  f"{ID}_{task}_ica_comp{suffix}.png"
        fig.savefig(str(output_file), dpi=150, bbox_inches='tight')
        plt.close(fig)

    # -- Apply ICA -- 
    raw_after_ica = raw.copy()
    ica_obj.apply(raw_after_ica)

    if len(raw_after_ica.info['bads']) > 0:
        print(f'Interpolating bad channels: {raw_after_ica.info["bads"]}')
        raw_after_ica.interpolate_bads(reset_bads=True)

    # -- save changes in log --
    delta = raw_before_ica.get_data(picks='eeg') - raw_after_ica.get_data(picks='eeg')
    rms_delta_uv = float(np.sqrt(np.mean(delta ** 2)) * 1e6)

    log["ica_n_excluded"] = len(exclude_idx)
    log["ica_excluded_idx"] = exclude_idx
    log["ica_excluded_labels"] = excluded_labels
    log["ica_rms_delta_uv"] = round(rms_delta_uv, 4)

    # raw after ica is the new data set
    raw = raw_after_ica
    output_p_fif = output_p / f"{ID}_{task}_preprocessed.fif"

    raw.save(str(output_p_fif), overwrite=True)
    print(f'Preprocessed here: {output_p_fif.parent}')

    log["status"] = "done"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("Preprocessing Log\n")
        f.write(f"{'='*50}\n")
        f.write(f"Timestamp       : {log['timestamp']}\n")
        f.write(f"Subject         : {subject_id}\n")
        f.write(f"Session         : {ses}\n")
        f.write(f"Task            : task-{task}\n")
        f.write(f"Input file      : {input_file.name}\n")
        f.write(f"Output file     : {output_p_fif.name}\n")
        f.write("\n--- PREP ---\n")
        f.write(f"Bad channels    : {log['prep_bad_channels']}\n")
        f.write(f"N bad channels  : {len(log['prep_bad_channels'])}\n")
        f.write("\n--- ICA ---\n")
        f.write(f"N excluded ICs  : {log['ica_n_excluded']}\n")
        f.write(f"Excluded indices: {log['ica_excluded_idx']}\n")
        f.write(f"Excluded labels : {log['ica_excluded_labels']}\n")
        f.write(f"RMS delta (uV)  : {log['ica_rms_delta_uv']}\n")
        f.write(f"\nStatus: {log['status']}\n")
    print(f'Per-file log saved -> {log_path.name}')

    return log


##-- Main --
if __name__ == "__main__":

    raw_dir = Path(r'C:/Users/chamery/Documents/EEG/CRM_EEG/data')
    fif_files = [f for f in raw_dir.rglob('*CRM_raw.fif') if f.is_file()]

    fif_files = fif_files[2:4]
    for f in fif_files:
        subject_id = f.stem.split('_')[0]
        input_file = f
        
        output_folder = Path(r'C:/Users/chamery/Documents/EEG/CRM_EEG/output')
        output_folder.mkdir(parents=True, exist_ok=True)
    





