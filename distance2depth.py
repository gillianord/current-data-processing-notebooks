#!/usr/bin/env python
# coding: utf-8

# In[ ]:

def distance2depth_variable_surface(datasets, auxiliary_data, cell_size, blanking, surface_cell, orientation_up, zcell=False):
    """
    Convert distance-from-sensor columns to depth columns using pressure bins.
    Returns updated datasets, depths and pressure bins used for the conversion.
    """
    import numpy as np
    import pandas as pd

    pressure = auxiliary_data["Pressure"].values
    nCells = datasets["velocity"].shape[1]
    depths, bins = find_depths(
        pressure, nCells, cell_size, blanking, surface_cell, orientation_up, zcell=zcell
    )
    depth_cols = np.round(depths, 1)
    covered_distance = nCells * cell_size + blanking
    updated = {}

    for name, df in datasets.items():
        index = df.index
        if max(depths) <= covered_distance:
            n_rows, n_cols = df.shape
        else:
            n_rows, n_cols = df.shape[0], len(depths)
        top_cell = n_cols-df.shape[1]
        data = df.values.copy()
        adjusted = np.full((n_rows, n_cols), np.nan)

        # Up-looking column order is applied once when raw data is loaded
        # (no fliplr here).
        if orientation_up:
            data = np.fliplr(data)
            for i in range(n_rows):
                for j in range(len(bins) - 1):
                    if bins[j] <= pressure[i] < bins[j + 1]:
                        start_src = len(bins) - 2 - j
                        width = df.shape[1] - len(bins) + 2 + j
                        if width > 0 and start_src < n_cols:
                            adjusted[i, top_cell:top_cell + width] = data[i, start_src:start_src + width]
                        break
        else:
            for i in range(n_rows):
                for j in range(len(bins) - 1):
                    if bins[j] <= pressure[i] < bins[j + 1]:
                        if j < n_cols:
                            adjusted[i, j:n_cols] = data[i, : n_cols - j]
                        break

        adjusted = adjusted[:, : len(depth_cols)]
        updated[name] = pd.DataFrame(adjusted, index=index, columns=depth_cols)

    return updated, depths, bins

def find_depths(pressure, nCells, cell_size, blanking, surface_cell, orientation_up, zcell=False):
    """
    Derives depths from pressure, number of cells, cell size, and blanking distance.
    bins are pressure thresholds used to shift cell data per ensemble.
    After wiggle is computed, depths are recalculated from the shifted bins so one
    depth level coincides with surface_cell.
    """
    import numpy as np

    pressure = np.asarray(pressure, dtype=float)
    covered_distance = nCells * cell_size + blanking
    lowpr = np.nanmin(pressure)
    hipr = np.nanmax(pressure)
    pressure_range = hipr - lowpr
    cell_range = (np.ceil(pressure_range / cell_size) + 1) * cell_size
    wiggle_room = np.round((cell_range - pressure_range), 1)
    bins = np.arange(lowpr - wiggle_room * 0.5, hipr + wiggle_room * 0.5 + 0.1, cell_size)

    def depths_from_bins(bins):
        import numpy as np
        if orientation_up:
            work_bins = bins
            if np.nanmax(pressure) < work_bins[-2]:
                work_bins = work_bins[:-1]
            if zcell:
                cell0 = work_bins[-1] - blanking - cell_size * 0.5
            else:
                cell0 = work_bins[-1] - blanking - cell_size * 1.5
            if cell0 <= covered_distance:
                depths = -1 * np.flipud(np.arange(-cell0, -cell0 + covered_distance - blanking, cell_size))
            else:
                depths = -1 * np.flipud(np.arange(-cell0, 0, cell_size))
            return depths, work_bins
    
        work_bins = bins
        if np.nanmin(pressure) > work_bins[1]:
            work_bins = work_bins[1:]
        if zcell:
            cell0 = work_bins[0] + blanking + cell_size * 0.5
        else:
            cell0 = work_bins[0] + blanking + cell_size * 1.5
        depths = np.arange(cell0, cell0 + covered_distance - blanking, cell_size)
        return depths, work_bins
        

    depths, _ = depths_from_bins(bins)

    wiggle = surface_cell - depths[(np.abs(depths - surface_cell)).argmin()]
    bins = np.arange(
        lowpr - wiggle_room / 2 + wiggle,
        hipr + wiggle_room / 2 + wiggle + 0.1,
        cell_size,
    )
    depths, bins = depths_from_bins(bins)

    return depths, bins

