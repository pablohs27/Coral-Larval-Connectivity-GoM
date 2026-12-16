# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 19:36:08 2026

@author: 100047025
"""

# CONNECTIVITY CLIMATOLOGY
#
# PART 1
#
# Initialization
# User settings
# Reef polygons
# Output folders
# Helper functions
#
# Pablo Hernández

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd

from shapely.geometry import Point


# USER SETTINGS
folder = Path(
    r"E:/PROYECTO_CORALARVAE_GOM/EXPERIMENTOS/Apalmata/"
)

reef_shp = Path(
    r"E:/PROYECTO_CORALARVAE_GOM/MAPAS/SHAPES/15Reefs_Buff1km/1km_buff_15reefs.shp"
)

output_folder = Path(
    r"E:/PROYECTO_CORALARVAE_GOM/CONNECTIVITY_CLIMATOLOGY/"
)

# Outputs per day
dt = 24

# Competency window
ic = 4
ec = 5

# Ignore self recruitment?
ignore_self = True

# Export precision
export_decimals = 6


# CREATE OUTPUT FOLDERS
annual_matrix_folder = output_folder / "Annual_Matrices"

annual_counts_folder = output_folder / "Annual_Counts"

climatology_folder = output_folder / "Climatology"

diagnostic_folder = output_folder / "Diagnostics"

stack_folder = output_folder / "Stack"


for path in [

    output_folder,

    annual_matrix_folder,

    annual_counts_folder,

    climatology_folder,

    diagnostic_folder,

    stack_folder

]:

    path.mkdir(
        parents=True,
        exist_ok=True
    )


print("Output folders created.")


# LOAD ZARR FILES

zarr_files = sorted(
    folder.glob("*.zarr")
)

print(f"Found {len(zarr_files)} Zarr files.")

if len(zarr_files) == 0:

    raise FileNotFoundError(
        "No Zarr files found."
    )


# LOAD REEF POLYGONS
gdf = gpd.read_file(reef_shp)

gdf = gdf.to_crs(epsg=4326)

reef_ids = np.sort(gdf["ORIG_FID"].unique()).astype(int)

polN = len(reef_ids)

reef_index = {

    rid: i

    for i, rid in enumerate(reef_ids)

}

reef_polygons = {

    int(row["ORIG_FID"]): row.geometry

    for _, row in gdf.iterrows()

}

print(f"Loaded {polN} reef polygons.")

# GLOBAL MATRICES
CM_counts_global = np.zeros((polN, polN), dtype=int)

released_global = np.zeros(polN, dtype=int)

# STACKS
CM_stack = []

Count_stack = []

Annual_summary = []


print("Global arrays initialized.")


# HELPER FUNCTIONS
def extract_year(filename):

    """
    Extract year from filename.
    """

    match = re.search(

        r"(20\d{2})",

        filename

    )

    if match:

        return int(match.group(1))

    else:

        return None


def competency_window(Nt):

    """
    Returns competency timesteps.
    """

    t_start = ic * dt

    t_end = min(

        ec * dt - 1,

        Nt - 1

    )

    return np.arange(

        t_start,

        t_end + 1

    )


def initialize_matrices():

    """
    Initialize annual matrices.
    """

    CM_counts = np.zeros(

        (polN, polN),

        dtype=int

    )

    released = np.zeros(

        polN,

        dtype=int

    )

    return CM_counts, released


def counts_to_percent(

    CM_counts,

    released_per_reef,

    evt

):

    """
    Convert counts into percentages.
    """

    CM_percent = np.zeros(

        CM_counts.shape,

        dtype=float

    )

    for i in range(polN):

        total_possible = (

            released_per_reef[i]

            * evt

        )

        if total_possible > 0:

            CM_percent[i, :] = (

                CM_counts[i, :]

                / total_possible

            ) * 100

    return CM_percent


def export_matrix(

    matrix,

    filename

):

    """
    Export connectivity matrix.
    """

    pd.DataFrame(

        matrix,

        index=reef_ids,

        columns=reef_ids

    ).to_csv(

        filename,

        float_format=f"%.{export_decimals}f"

    )


print("Helper functions loaded.")


# READY

print()

print("Initialization complete.")

print("--------------------------------")

print(f"Years detected : {len(zarr_files)}")

print(f"Reefs          : {polN}")

print(f"Output folder  : {output_folder}")

print("--------------------------------")


# ENTREGA 2

# 1. assign_origin()

def assign_origin(lon, lat):

    """
    Assign every particle to its release reef.

    Returns
    -------
    ir : ndarray

        Origin reef ID for every particle.

        -1 means "outside every reef".
    """

    N = lon.shape[1]

    # -1 = outside every reef
    ir = np.full(
        N,
        -1,
        dtype=int
    )

    for p in range(N):

        if np.isnan(lon[0, p]) or np.isnan(lat[0, p]):
            continue

        point = Point(
            lon[0, p],
            lat[0, p]
        )

        for rid, polygon in reef_polygons.items():

            if polygon.intersects(point):

                ir[p] = rid
                break

    return ir

# 2. detect_settlement()
def detect_settlement(lon, lat, times):

    """
    Detect reef occupancy during the
    competency window.

    Returns
    -------
    eps : ndarray

        (particle x competency observation)

        Contains reef IDs.

        -1 means "outside every reef".
    """

    N = lon.shape[1]

    evt = len(times)

    # -1 = outside every reef
    eps = np.full(
        (N, evt),
        -1,
        dtype=int
    )

    for it, t in enumerate(times):

        valid = (

            ~np.isnan(lon[t, :])

            &

            ~np.isnan(lat[t, :])

        )

        idx = np.where(valid)[0]

        if len(idx) == 0:
            continue

        points = gpd.GeoDataFrame(

            {

                "particle": idx

            },

            geometry=gpd.points_from_xy(

                lon[t, idx],

                lat[t, idx]

            ),

            crs="EPSG:4326"

        )

        joined = gpd.sjoin(

            points,

            gdf[
                ["ORIG_FID", "geometry"]
            ],

            how="left",

            predicate="within"

        )

        for _, row in joined.iterrows():

            if not pd.isna(row["ORIG_FID"]):

                eps[
                    int(row["particle"]),
                    it
                ] = int(row["ORIG_FID"])

    return eps

# 3. build_connectivity()
def build_connectivity(ir, eps):

    """
    Build annual connectivity matrix.

    Returns
    -------

    CM_counts

    released_per_reef
    """

    CM_counts, released = initialize_matrices()

    # Released particles

    for reef in ir:

        if reef != -1:

            released[
                reef_index[reef]
            ] += 1

    # Connectivity

    N = len(ir)

    for p in range(N):

        origin = ir[p]

        if origin == -1:
            continue

        i = reef_index[origin]

        for reef in eps[p]:

            if reef == -1:
                continue

            if ignore_self and reef == origin:
                continue

            j = reef_index[reef]

            CM_counts[i, j] += 1

    return CM_counts, released

# 4. annual_statistics()

def annual_statistics(

    year,

    CM_counts,

    CM_percent,

    released,

    eps

):

    """
    Compute annual connectivity statistics.

    Returns
    -------

    dict
    """

    unique_connections = np.sum(
        CM_counts > 0
    )

    possible_connections = polN * (polN - 1)

    connectance = (

        unique_connections

        / possible_connections

    )

    positive = CM_percent[
        CM_percent > 0
    ]

    if len(positive):

        mean_percent = positive.mean()

        median_percent = np.median(
            positive
        )

        max_percent = positive.max()

    else:

        mean_percent = 0

        median_percent = 0

        max_percent = 0

    stats = {

        "Year": year,

        "Released_particles":

            released.sum(),

        "Settlement_observations":

            np.sum(eps != -1),

        "Unique_connections":

            unique_connections,

        "Connectance":

            connectance,

        "Mean_percent":

            mean_percent,

        "Median_percent":

            median_percent,

        "Maximum_percent":

            max_percent

    }

    return stats

# MAIN LOOP
# Process every simulation year

print("\nStarting annual processing...\n")

for zarr_path in zarr_files:

    # YEAR

    year = extract_year(zarr_path.name)

    print(f"Processing {year}...")

    # LOAD ZARR

    ds = xr.open_zarr(zarr_path)

    lon = ds.lon.values.T
    lat = ds.lat.values.T

    Nt, N = lon.shape

    # COMPETENCY WINDOW

    times = competency_window(Nt)

    evt = len(times)

    # ASSIGN ORIGIN

    ir = assign_origin(
        lon,
        lat
    )

    # DETECT SETTLEMENT

    eps = detect_settlement(
        lon,
        lat,
        times
    )

    # BUILD CONNECTIVITY-

    CM_counts, released = build_connectivity(
        ir,
        eps
    )

    CM_percent = counts_to_percent(
        CM_counts,
        released,
        evt
    )

    # EXPORT ANNUAL MATRICES

    export_matrix(

        CM_counts,

        annual_counts_folder /

        f"Counts_{year}.csv"

    )


    export_matrix(

        CM_percent,

        annual_matrix_folder /

        f"CM_{year}.csv"

    )
    
    # STORE STACKS

    Count_stack.append(
        CM_counts.copy()
    )

    CM_stack.append(
        CM_percent.copy()
    )

    # GLOBAL CLIMATOLOGY

    CM_counts_global += CM_counts

    released_global += released

    # DIAGNOSTICS

    stats = annual_statistics(

        year,

        CM_counts,

        CM_percent,

        released,

        eps

    )

    Annual_summary.append(
        stats
    )


    # SCREEN REPORT

    print(
        f"   Released particles       : {released.sum()}"
    )

    print(
        f"   Settlement observations  : {np.sum(eps != -1)}"
    )

    print(
        f"   Unique connections       : {stats['Unique_connections']}"
    )

    print(
        f"   Mean settlement (%)      : {stats['Mean_percent']:.3f}"
    )

    print(
        f"   Maximum settlement (%)   : {stats['Maximum_percent']:.3f}"
    )

    print()

print("----------------------------------------")
print("Annual processing finished.")
print("----------------------------------------")

#ENTREGA 3
# BUILD CLIMATOLOGY

print("\nBuilding climatology...")

# Convert stacks to NumPy arrays
CM_stack = np.stack(CM_stack)
Count_stack = np.stack(Count_stack)

print(f"CM stack shape     : {CM_stack.shape}")
print(f"Counts stack shape : {Count_stack.shape}")

# Mean climatological matrix

CM_climatology = CM_stack.mean(axis=0)

Counts_climatology = Count_stack.mean(axis=0)

# Standard deviation

CM_std = CM_stack.std(axis=0)

Counts_std = Count_stack.std(axis=0)

# Coefficient of variation (%)

CM_cv = np.zeros_like(CM_climatology)

mask = CM_climatology > 0

CM_cv[mask] = (
    CM_std[mask] /
    CM_climatology[mask]
) * 100

print("Climatology computed.")

# EXPORT CLIMATOLOGY

export_matrix(

    CM_climatology,

    climatology_folder /

    "CM_Climatology.csv"

)

export_matrix(

    Counts_climatology,

    climatology_folder /

    "Counts_Climatology.csv"

)

export_matrix(

    CM_std,

    climatology_folder /

    "CM_STD.csv"

)

export_matrix(

    CM_cv,

    climatology_folder /

    "CM_CV.csv"

)

print("Climatology exported.")

# SAVE STACKS
np.save(

    stack_folder /

    "CM_stack.npy",

    CM_stack

)

np.save(

    stack_folder /

    "Count_stack.npy",

    Count_stack

)

print("Stacks saved.")

# EXPORT ANNUAL SUMMARY

Annual_summary = pd.DataFrame(
    Annual_summary
)

Annual_summary = Annual_summary.sort_values(
    "Year"
)

Annual_summary.to_csv(

    diagnostic_folder /

    "Annual_Summary.csv",

    index=False

)

print("Annual summary exported.")


# FINAL REPORT
print()
print("CONNECTIVITY CLIMATOLOGY COMPLETED")

print()

print(f"Years processed        : {len(CM_stack)}")

print(f"Reefs                  : {polN}")

print(f"Mean connectance       : {Annual_summary['Connectance'].mean():.3f}")

print(f"Mean settlement (%)    : {Annual_summary['Mean_percent'].mean():.3f}")

print(f"Maximum settlement (%) : {Annual_summary['Maximum_percent'].max():.3f}")

print(f"Mean unique links      : {Annual_summary['Unique_connections'].mean():.1f}")

print()

print("Output directory")

print(output_folder)

print()

print("Done.")
