#!/usr/bin/env python
# coding: utf-8


def read_nortek_prf_wpr_data(file_path):
    """Load grid datasets from Nortek .prf/.wpr text exports (.hdr, .sen, .a*, .v*)."""
    import os
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta
    from DMUV import WATERuv2dm
    import warnings
    warnings.filterwarnings('ignore')

    file_name = os.path.basename(file_path)
    basename = os.path.splitext(file_name)[0]
    directory = os.path.dirname(file_path) or "."

    def companion(ext):
        return os.path.join(directory, f"{basename}.{ext}")

    required = ["hdr", "sen", "a1", "a2", "a3", "v1", "v2", "v3"]
    missing = [ext for ext in required if not os.path.isfile(companion(ext))]
    if missing:
        raise FileNotFoundError(
            "Missing companion files for "
            f"{basename}: {', '.join('.' + ext for ext in missing)}"
        )

    file_sections = read_sections_from_hdr(companion("hdr"))
    nCells = int(file_sections[2].strip().split("\n")[1][-2:])
    cell_size = float(file_sections[2].strip().split("\n")[2][-6:-3]) / 100  # cm to m
    blanking = float(file_sections[2].strip().split("\n")[6][-6:-2])
    distance = np.arange(blanking + cell_size, blanking + cell_size * nCells + 1, cell_size)

    columns = [
        "m", "d", "Y", "H", "M", "S", "ec", "sc", "bv", "ss",
        "Heading", "Pitch", "Roll", "Pressure", "Temperature", "i1", "i2",
    ]
    aux_raw = pd.read_csv(companion("sen"), sep=r"\s+", header=None, names=columns)

    date_obj = [
        datetime(
            int(aux_raw.Y[i]),
            int(aux_raw.m[i]),
            int(aux_raw.d[i]),
            int(aux_raw.H[i]),
            int(aux_raw.M[i]),
        )
        + timedelta(seconds=float(aux_raw.S[i]))
        for i in range(len(aux_raw))
    ]
    # Keep fractions of a second when sampling is faster than 1 Hz so timestamps stay unique.
    date_obj = _timestamps_with_unique_fractions(date_obj)

    auxiliary_data = pd.DataFrame(
        {
            "Heading": aux_raw.Heading.values,
            "Pitch": aux_raw.Pitch.values,
            "Roll": aux_raw.Roll.values,
            "Temperature": aux_raw.Temperature.values,
            "Pressure": aux_raw.Pressure.values,
        },
        index=date_obj,
    )

    a1 = pd.read_csv(companion("a1"), sep=r"\s+", header=None, names=distance)
    a2 = pd.read_csv(companion("a2"), sep=r"\s+", header=None, names=distance)
    a3 = pd.read_csv(companion("a3"), sep=r"\s+", header=None, names=distance)
    v1 = pd.read_csv(companion("v1"), sep=r"\s+", header=None, names=distance)
    v2 = pd.read_csv(companion("v2"), sep=r"\s+", header=None, names=distance)
    v3 = pd.read_csv(companion("v3"), sep=r"\s+", header=None, names=distance)

    for col in a1.select_dtypes(include=["object"]).columns:
        a1[col] = a1[col].str.strip()
        a2[col] = a2[col].str.strip()
        a3[col] = a3[col].str.strip()
        v1[col] = v1[col].str.strip()
        v2[col] = v2[col].str.strip()
        v3[col] = v3[col].str.strip()

    a1.index = date_obj
    a2.index = date_obj
    a3.index = date_obj
    v1.index = date_obj
    v2.index = date_obj
    v3.index = date_obj

    ss = (a1 + a2 + a3) / 3

    d = np.zeros(v1.shape)
    m = np.zeros(v1.shape)
    for i in range(nCells):
        dir_col, mag_col = WATERuv2dm(
            v1.iloc[:, i].to_numpy().ravel(),
            v2.iloc[:, i].to_numpy().ravel(),
        )
        d[:, i] = dir_col
        m[:, i] = mag_col
    direction = pd.DataFrame(d, index=date_obj, columns=v1.columns)
    velocity = pd.DataFrame(m, index=date_obj, columns=v1.columns)

    datasets = {
        "signal_beam1": a1,
        "signal_beam2": a2,
        "signal_beam3": a3,
        "average_signal": ss,
        "E": v1,
        "N": v2,
        "U": v3,
        "direction": direction,
        "velocity": velocity,
    }
    return datasets, auxiliary_data, cell_size, blanking

def _timestamps_with_unique_fractions(times):
    """Keep sub-second precision only when whole seconds would not be unique."""
    whole_seconds = [t.replace(microsecond=0) for t in times]
    if len(set(whole_seconds)) == len(times):
        return _ensure_unique_datetimes(whole_seconds)
    return _ensure_unique_datetimes(times)

def _ensure_unique_datetimes(times):
    """Make datetime labels unique by adding microsecond offsets to duplicates."""
    import datetime as dt

    times = list(times)
    if len(times) <= 1:
        return times

    seen = {}
    unique = []
    for t in times:
        n = seen.get(t, 0)
        unique.append(t + dt.timedelta(microseconds=n))
        seen[t] = n + 1
    return unique
    
def read_sections_from_hdr(filepath, separator_line="---------------------------------------------------------------------"):
    """
    Reads a text file and splits its content into sections based on a separator line.
    Input:filepath (str): The path to the text file.
        separator_line (str): The string representing the separator line. Default set to dashes in .hdr files.
    Output: list: A list of strings, where each string represents a section of the file.
              Empty lines and leading/trailing whitespace are removed from sections.
    """
    sections = []
    current_section_lines = []

    with open(filepath, 'r') as file:
        for line in file:
            stripped_line = line.strip()  # Remove leading/trailing whitespace and newline characters 

            if stripped_line == separator_line:
                # A separator line is found, so a section ends
                if current_section_lines:  # Add the accumulated lines as a section if not empty
                    sections.append("\n".join(current_section_lines))
                current_section_lines = []  # Reset for the next section
            else:
                # Accumulate lines within the current section
                current_section_lines.append(stripped_line)

    # Add the last section if there are remaining lines after the last separator
    if current_section_lines:
        sections.append("\n".join(current_section_lines))

    return sections