## Speech Decoding on CRM

##-- Libraries --
from pathlib import Path
import mne
import glob
import numpy as np
from pyprep.prep_pipeline import PrepPipeline

## -- global -- a deplacer dans un fichier settings.txt
task = 'SIS'
verbose= True
reref = 'avg' # reref = 'avg' ou 'REST'
line_freq = 50
montage = mne.channels.make_standard_montage('biosemi64')

## -- Functions -- 

def preprocess(ID, ses, input_file, output_file, reref):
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
    ica_png_path = output_file.parent / f"{file_stem}_ica_components.png"

    raw = mne.io.read_raw_fif(input_file, preload=True, verbose=verbose)
    raw._data *= 1e-6  # BioSemi uV -> V
    print(f"Loaded shape={raw.get_data().shape} sfreq={raw.info['sfreq']} Hz")

    #Rereference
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

    # PREP pipeline (Bigdely-Shamlo et al., 2015)
    prep_params = {
        'ref_chs': 'eeg',
        'reref_chs': 'eeg',
        'line_freqs': np.array([line_freq]),
    }
    
    prep_pipeline = PrepPipeline(raw, prep_params, montage)
    prep_pipeline.fit()
    raw = prep_pipeline.raw.copy()
    log["prep_bad_channels"] = list(raw.info["bads"])

    print(f'PREP done. Bad channels: {raw.info["bads"]}')

    # Bandpass filter
    raw.filter(l_freq=bandpass_l_freq, h_freq=bandpass_h_freq, verbose=verbose)
    print(f'Bandpass filter applied ({bandpass_l_freq}-{bandpass_h_freq} Hz)')

    # ICA + ICLabel
    print('Running ICA...')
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

    ic_labels = label_components(raw_ica, ica_obj, method='iclabel')
    labels = ic_labels['labels']
    exclude_idx = [
        idx for idx, label in enumerate(labels)
        if label not in ['brain', 'other', 'muscle artifact', 'line noise']
    ]
    ica_obj.exclude = exclude_idx
    excluded_labels = [labels[i] for i in exclude_idx]
    print(f'ICA: excluding {len(exclude_idx)} component(s) -> {list(zip(exclude_idx, excluded_labels))}')

    output_file.parent.mkdir(parents=True, exist_ok=True)
    figs = ica_obj.plot_components(show=False)
    if not isinstance(figs, list):
        figs = [figs]
    for page, fig in enumerate(figs):
        suffix = f"_p{page + 1}" if len(figs) > 1 else ""
        png_path = output_file.parent / f"{file_stem}_ica_components{suffix}.png"
        fig.savefig(str(png_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
    print(f'ICA topomap saved -> {ica_png_path.name}{"s" if len(figs) > 1 else ""}')

    raw_after_ica = raw.copy()
    ica_obj.apply(raw_after_ica)

    if len(raw_after_ica.info['bads']) > 0:
        print(f'Interpolating bad channels: {raw_after_ica.info["bads"]}')
        raw_after_ica.interpolate_bads(reset_bads=True)

    delta = raw_before_ica.get_data(picks='eeg') - raw_after_ica.get_data(picks='eeg')
    rms_delta_uv = float(np.sqrt(np.mean(delta ** 2)) * 1e6)
    print(f'RMS change after ICA: {rms_delta_uv:.3f} uV')

    log["ica_n_excluded"] = len(exclude_idx)
    log["ica_excluded_idx"] = exclude_idx
    log["ica_excluded_labels"] = excluded_labels
    log["ica_rms_delta_uv"] = round(rms_delta_uv, 4)

    raw = raw_after_ica

    output_file.parent.mkdir(parents=True, exist_ok=True)
    raw.save(str(output_file), overwrite=True)
    print(f'Preprocessed file saved -> {output_file.name}')

    log["status"] = "done"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("Preprocessing Log\n")
        f.write(f"{'='*50}\n")
        f.write(f"Timestamp       : {log['timestamp']}\n")
        f.write(f"Subject         : {subject_id}\n")
        f.write(f"Session         : {session_id}\n")
        f.write(f"Task            : task-{task_name}\n")
        f.write(f"Input file      : {input_file.name}\n")
        f.write(f"Output file     : {output_file.name}\n")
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
    verbose = True

    raw_dir = Path(r'C:/Users/chamery/Documents/EEG/CRM_EEG/data')
    fif_files = [f for f in raw_dir.rglob('*.fif') if f.is_file()]

    for f in fif_files:
        subject_id = f.name
    





