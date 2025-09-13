"""
ECG data processing functions for upstroke detection.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
import neurokit2 as nk
from scipy.signal import savgol_filter


def process_ecg_record(record_id, segment_dir, is_test=False, 
                      pn_dir='mitdb', lead=0, pre_sec=0.10, post_sec=0.30,
                      post_label_sec_min=0.010, post_label_sec_max=0.150):
    """
    Process a single ECG record: load, detect R-peaks, extract segments, and label upstrokes.
    
    Args:
        record_id (str): Record identifier
        segment_dir (str): Directory to save segments
        is_test (bool): Whether this is test data (affects visualization)
        pn_dir (str): PhysioNet database name
        lead (int): ECG lead to use
        pre_sec (float): Seconds before R-peak to include
        post_sec (float): Seconds after R-peak to include
        post_label_sec_min (float): Start time for upstroke search (seconds after R)
        post_label_sec_max (float): End time for upstroke search (seconds after R)
    
    Returns:
        pd.DataFrame: Annotations for the processed segments
    """
    print(f"Processing record {record_id}...")

    # Fetch record from PhysioNet
    record = wfdb.rdrecord(f'{pn_dir}/{record_id}', pn_dir=pn_dir)
    signal = record.p_signal[:, lead].astype(np.float32)
    fs = int(record.fs)

    # Detect R-peaks using NeuroKit2
    _, info = nk.ecg_peaks(signal, sampling_rate=fs)
    rpeaks = info['ECG_R_Peaks']
    print(f"Found {len(rpeaks)} R-peaks in record {record_id}")

    # Skip visualization for test records to reduce output
    if not is_test:
        # Visualize first 5 seconds of ECG with R-peaks
        plt.figure(figsize=(12, 3))
        dur = min(5*fs, len(signal))
        plt.plot(signal[:dur], label=f"ECG {record_id} (first 5 s)")
        rseg = rpeaks[rpeaks < dur]
        plt.scatter(rseg, signal[rseg], s=12, color='red', label="R-peaks")
        plt.legend()
        plt.title(f"Record {record_id} preview with R-peaks")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.show()

    # Build segments around each R-peak and label upstroke points
    pre = int(pre_sec * fs)
    post = int(post_sec * fs)
    seg_len = pre + post

    label_from = int(post_label_sec_min * fs)
    label_upto = int(min(post_label_sec_max * fs, post))

    seg_rows = []
    seg_index = 0

    for r in rpeaks:
        start = r - pre
        end = r + post
        if start < 0 or end > len(signal):
            continue  # skip beats near boundaries

        seg = signal[start:end].copy()

        # Smooth the segment for stable derivative calculation
        if seg_len >= 11:
            seg_smooth = savgol_filter(seg, window_length=11, polyorder=3)
        else:
            seg_smooth = seg

        # Calculate derivative in post-R region only
        deriv = np.diff(seg_smooth, prepend=seg_smooth[0])
        search_region = deriv[pre + label_from : pre + label_upto]
        if len(search_region) == 0:
            continue

        # Find point with maximum derivative (upstroke point)
        rel_idx = np.argmax(search_region)
        upstroke_idx_in_seg = pre + label_from + int(rel_idx)

        # Normalized label [0,1]
        upstroke_rel = upstroke_idx_in_seg / float(seg_len)

        # Save segment and metadata
        fname = f"seg_{record_id}_{seg_index}.npy"
        np.save(os.path.join(segment_dir, fname), seg.astype(np.float32))

        seg_rows.append({
            "record": record_id,
            "file": fname,
            "fs": fs,
            "seg_len": seg_len,
            "r_in_seg": pre,  # R-peak position in segment
            "up_idx": upstroke_idx_in_seg,
            "up_rel": upstroke_rel,
            "global_r": int(r),
            "seg_start": int(start),
            "seg_end": int(end),
        })
        seg_index += 1

    return pd.DataFrame(seg_rows)
