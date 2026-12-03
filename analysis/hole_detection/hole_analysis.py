import itertools
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


PARAM_RANGES = {
    "AFR": (10.0, 16.0),
    "SPEED": (3000.0, 12000.0),
    "THROTTLE_ANGLE": (90.0, 90.0),
    "converging_restrictor_length": (1.0, 100.0),
    "restrictor_diverging_length": (1.0, 200.0),
    "runner_diameter": (10.0, 120.0),
    "Runner_length": (1.0, 300.0),
    "runner_converging_length": (5.0, 100.0),
    "Plenum_diameter": (10.0, 300.0),
    "intake_valve_dur": (0.5, 1.5),
    "intake_valve_lift": (0.5, 2.0),
    "Intake_cycle": (450.0, 480.0),
    "CR": (8.0, 15.0),
    "exhuast_valve_dur": (0.5, 1.5),
    "exhuast_valve_lift": (0.5, 2.0),
    "Exhuast_cycle": (240.0, 265.0),
    "exhuast_diameter": (10.0, 120.0),
    "Exhuast_expansion_length": (1.0, 100.0),
    "exhuast_length": (1.0, 1000.0),
    "throttle_size": (30.0, 30.0),
}


csv_path = Path("../../data/processed/merged_out.csv")
ignore_column = "brake_torque"

synthetic_n = 250000
random_seed = 42
boundary_fraction_threshold = 0.05
pair_bins = 35
one_d_bins = 40
top_hole_candidates = 500
cluster_count = 8
max_pair_plots = 25
outdir = Path("outputs/hole_analysis_outputs")


def boundary_distance_fraction(value: float, min_val: float, max_val: float) -> float:
    if max_val == min_val:
        return 0.5
    pos = (value - min_val) / (max_val - min_val)
    return min(pos, 1.0 - pos)


# Generate a synthetic possible dataset with a random distribution
def generate_synthetic_reference(columns, n_samples, random_seed):
    rng = np.random.default_rng(random_seed)
    data = {}
    for col in columns:
        low, high = PARAM_RANGES[col]
        if low == high:
            data[col] = np.full(n_samples, low, dtype=float)
        # Required becuase SPEED is an int, not a float
        elif col == "SPEED":
            data[col] = rng.integers(int(low), int(high) + 1, size=n_samples)
        else:
            data[col] = rng.uniform(low, high, size=n_samples)
    return pd.DataFrame(data)


# scale the columns onto a shared scale so Speed doesn't dominate distance comparisons
# Mean of column is 0, standard deviation is 1
def normalize_with_real(real_df, synth_df, columns):
    scaler = StandardScaler()
    X_real = scaler.fit_transform(real_df[columns])
    X_synth = scaler.transform(synth_df[columns])
    return X_real, X_synth


# Finds the closest real configuration to each synthetic configuration using Nearest Neighbors algorithm
# dists is the distance between real and synth, inds is the index to the nearest neighbor in X_real
def nearest_distance_scores(X_real, X_synth):
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(X_real)
    dists, inds = nn.kneighbors(X_synth)
    return dists[:, 0], inds[:, 0]


# check if the rows are in the interior or exterior of the allowed ranges
# returns a mask of booleans for whether they are interior
def interior_mask(df, columns, boundary_fraction_threshold=0.05):
    mask = np.ones(len(df), dtype=bool)
    for col in columns:
        low, high = PARAM_RANGES[col]
        if low == high:
            continue
        vals = df[col].to_numpy(dtype=float)
        frac = np.minimum((vals - low) / (high - low), (high - vals) / (high - low))
        mask &= frac > boundary_fraction_threshold
    return mask


def save_1d_hist_comparisons(real_df, synth_df, columns, outdir, bins):
    summaries = []

    for col in columns:
        low, high = PARAM_RANGES[col]
        if low == high:
            continue

        real_vals = real_df[col].to_numpy(dtype=float)
        synth_vals = synth_df[col].to_numpy(dtype=float)

        real_hist, edges = np.histogram(real_vals, bins=bins, range=(low, high))
        synth_hist, _ = np.histogram(synth_vals, bins=edges)

        real_density = real_hist / max(real_hist.sum(), 1)
        synth_density = synth_hist / max(synth_hist.sum(), 1)

        ratio = np.divide(
            real_density,
            synth_density,
            out=np.zeros_like(real_density, dtype=float),
            where=synth_density > 0,
        )

        bin_summary = pd.DataFrame({
            "column": col,
            "bin_center": (edges[:-1] + edges[1:]) / 2,
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "real_count": real_hist,
            "synthetic_count": synth_hist,
            "real_density": real_density,
            "synthetic_density": synth_density,
            "observed_expected_ratio": ratio,
        })
        summaries.append(bin_summary.loc[(synth_hist > 0) & (ratio < 0.5)])

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(synth_vals, bins=edges, density=True, alpha=0.5, label="Synthetic expected")
        ax.hist(real_vals, bins=edges, density=True, alpha=0.5, label="Observed")
        ax.set(xlabel=col, ylabel="Density", title=f"1D Distribution Comparison: {col}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"hist_{col}.png", dpi=180)
        plt.close(fig)

    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    summary.to_csv(outdir / "suspicious_1d_bins.csv", index=False)


def save_2d_pair_analysis(real_df, synth_df, columns, outdir, pair_bins=35, max_pairs=25):
    outdir.mkdir(parents=True, exist_ok=True)
    pair_rows = []

    # choose top varying columns first to keep output manageable
    variances = real_df[columns].var().sort_values(ascending=False)
    candidate_cols = variances.index.tolist()
    pairs = list(itertools.combinations(candidate_cols, 2))[:max_pairs]

    for c1, c2 in pairs:
        l1, h1 = PARAM_RANGES[c1]
        l2, h2 = PARAM_RANGES[c2]
        if l1 == h1 or l2 == h2:
            continue

        xr = real_df[c1].to_numpy(dtype=float)
        yr = real_df[c2].to_numpy(dtype=float)
        xs = synth_df[c1].to_numpy(dtype=float)
        ys = synth_df[c2].to_numpy(dtype=float)

        real_hist, xedges, yedges = np.histogram2d(xr, yr, bins=pair_bins, range=[[l1, h1], [l2, h2]])
        synth_hist, _, _ = np.histogram2d(xs, ys, bins=[xedges, yedges])

        real_density = real_hist / max(real_hist.sum(), 1)
        synth_density = synth_hist / max(synth_hist.sum(), 1)
        ratio = np.divide(
            real_density,
            synth_density,
            out=np.zeros_like(real_density, dtype=float),
            where=synth_density > 0,
        )

        suspicious = np.argwhere((synth_hist >= 3) & (ratio < 0.35))
        for i, j in suspicious:
            pair_rows.append({
                "col1": c1,
                "col2": c2,
                "x_left": xedges[i],
                "x_right": xedges[i + 1],
                "y_left": yedges[j],
                "y_right": yedges[j + 1],
                "real_count": int(real_hist[i, j]),
                "synthetic_count": int(synth_hist[i, j]),
                "observed_expected_ratio": float(ratio[i, j]),
            })

        # ratio plot
        plt.figure(figsize=(8, 6))
        plt.imshow(
            ratio.T,
            origin="lower",
            aspect="auto",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            vmin=0,
            vmax=min(1.5, np.nanmax(ratio) if np.isfinite(ratio).any() else 1.0),
        )
        plt.colorbar(label="Observed / Expected density")
        plt.xlabel(c1)
        plt.ylabel(c2)
        plt.title(f"2D Coverage Ratio: {c1} vs {c2}")
        plt.tight_layout()
        plt.savefig(outdir / f"ratio_{c1}_vs_{c2}.png", dpi=180)
        plt.close()

    pd.DataFrame(pair_rows).to_csv(outdir / "suspicious_2d_bins.csv", index=False)


def make_hole_candidate_table(
    synth_df,
    real_df,
    columns,
    synth_to_real_dist,
    synth_to_real_ind,
    top_n=500,
    boundary_fraction_threshold=0.05,
    cluster_count=8,
):
    synth = synth_df.copy()
    synth["nearest_real_distance"] = synth_to_real_dist
    synth["nearest_real_row_index_position"] = synth_to_real_ind
    synth["nearest_real_original_index"] = real_df.index.to_numpy()[synth_to_real_ind]

    # filter to interior only
    synth["is_interior"] = interior_mask(synth, columns, boundary_fraction_threshold)
    synth = synth[synth["is_interior"]].copy()
    # longest distance between points
    synth = synth.sort_values("nearest_real_distance", ascending=False).head(top_n).copy()

    # cluster candidate holes
    variable_cols = [c for c in columns if PARAM_RANGES[c][0] != PARAM_RANGES[c][1]] # only use columns with actual ranges
    scaler = StandardScaler()
    X = scaler.fit_transform(synth[variable_cols])
    km = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    synth["hole_cluster"] = km.fit_predict(X)

    # build value table
    value_rows = []
    for _, row in synth.iterrows():
        row_idx = int(row.name)
        for col in variable_cols:
            low, high = PARAM_RANGES[col]
            val = float(row[col])
            value_rows.append({
                "candidate_row_index": row_idx,
                "hole_cluster": int(row["hole_cluster"]),
                "column_name": col,
                "allowed_min": low,
                "allowed_max": high,
                "actual_value": val,
                "boundary_distance_fraction": float(boundary_distance_fraction(val, low, high)),
                "nearest_real_distance": float(row["nearest_real_distance"]),
                "nearest_real_original_index": int(row["nearest_real_original_index"]),
            })

    value_table = pd.DataFrame(value_rows)
    return synth, value_table


def summarize_hole_clusters(candidate_df, columns):
    variable_cols = [c for c in columns if PARAM_RANGES[c][0] != PARAM_RANGES[c][1]]
    rows = []

    for cluster_id, group in candidate_df.groupby("hole_cluster"):
        row = {
            "hole_cluster": int(cluster_id),
            "count": int(len(group)),
            "mean_nearest_real_distance": float(group["nearest_real_distance"].mean()),
            "max_nearest_real_distance": float(group["nearest_real_distance"].max()),
        }
        for col in variable_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_min"] = float(group[col].min())
            row[f"{col}_max"] = float(group[col].max())
        rows.append(row)

    return pd.DataFrame(rows).sort_values("mean_nearest_real_distance", ascending=False)




outdir.mkdir(parents=True, exist_ok=True)

if not csv_path.exists():
    raise FileNotFoundError(f"CSV not found: {csv_path}")

df = pd.read_csv(csv_path)

if ignore_column in df.columns:
    df = df.drop(columns=[ignore_column])

numeric_df = df.select_dtypes(include=[np.number]).copy()
columns = [c for c in numeric_df.columns if c in PARAM_RANGES]

# keep all usable numeric columns, but geometric work focuses on variable columns
numeric_df = numeric_df[columns]
real_df = numeric_df.dropna().copy()

print("Loaded observed CSV")
print(f"Rows used: {len(real_df)}")
print(f"Columns used: {columns}")

# create a synthetic dataset to expose missing converage, and serve as an expected sampling baseline
synth_df = generate_synthetic_reference(columns, n_samples=synthetic_n, random_seed=random_seed)
synth_df.to_csv(outdir / "synthetic_reference_sample.csv", index=False)

# filter out constant columns
variable_columns = [c for c in columns if PARAM_RANGES[c][0] != PARAM_RANGES[c][1]]

print("Normalizing real and synthetic points using real data scaling")
X_real, X_synth = normalize_with_real(real_df, synth_df, variable_columns)

synth_to_real_dist, synth_to_real_ind = nearest_distance_scores(X_real, X_synth)

# save nearest distance information, and whether they are on the exterior or interior
synth_scored = synth_df.copy()
synth_scored["nearest_real_distance"] = synth_to_real_dist
synth_scored["nearest_real_original_index"] = real_df.index.to_numpy()[synth_to_real_ind]
synth_scored["is_interior"] = interior_mask(synth_df, variable_columns, boundary_fraction_threshold)
synth_scored.to_csv(outdir / "synthetic_scored_points.csv", index=False)

save_1d_hist_comparisons(real_df, synth_df, variable_columns, outdir / "1d_histograms", bins=one_d_bins)


print("Saving 2D expected-vs-observed pair analyses")
save_2d_pair_analysis(
    real_df,
    synth_df,
    variable_columns,
    outdir / "2d_pairs",
    pair_bins=pair_bins,
    max_pairs=max_pair_plots,
)

print("Selecting top interior synthetic hole candidates")
candidate_df, value_table_df = make_hole_candidate_table(
    synth_df=synth_df,
    real_df=real_df,
    columns=variable_columns,
    synth_to_real_dist=synth_to_real_dist,
    synth_to_real_ind=synth_to_real_ind,
    top_n=top_hole_candidates,
    boundary_fraction_threshold=boundary_fraction_threshold,
    cluster_count=cluster_count,
)

candidate_df.to_csv(outdir / "top_hole_candidates.csv", index=False)
value_table_df.to_csv(outdir / "top_hole_candidate_values.csv", index=False)

cluster_summary = summarize_hole_clusters(candidate_df, variable_columns)
cluster_summary.to_csv(outdir / "hole_cluster_summary.csv", index=False)

print("\nTop candidate hole points:")
cols_to_show = ["nearest_real_distance", "hole_cluster"] + variable_columns[:6]
print(candidate_df[cols_to_show].head(20).to_string(index=False))

print("\nHole cluster summary:")
print(cluster_summary[["hole_cluster", "count", "mean_nearest_real_distance", "max_nearest_real_distance"]].to_string(index=False))


# overall summary
summary = pd.DataFrame([{
    "observed_rows_used": len(real_df),
    "columns_used": ", ".join(columns),
    "variable_columns_used": ", ".join(variable_columns),
    "synthetic_reference_rows": synthetic_n,
    "boundary_fraction_threshold": boundary_fraction_threshold,
    "pair_bins": pair_bins,
    "one_d_bins": one_d_bins,
    "top_hole_candidates_requested": top_hole_candidates,
    "top_hole_candidates_returned": len(candidate_df),
    "max_synthetic_to_real_distance": float(np.max(synth_to_real_dist)),
    "mean_synthetic_to_real_distance": float(np.mean(synth_to_real_dist)),
    "median_synthetic_to_real_distance": float(np.median(synth_to_real_dist)),
}])
summary.to_csv(outdir / "summary.csv", index=False)
