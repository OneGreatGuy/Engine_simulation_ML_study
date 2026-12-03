import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt


def find_space_holes_with_pca(
    csv_path,
    ignore_column,
    k,
    zscore_threshold,
    grid_bins,
    low_density_percentile,
    output_sparse_csv,
    output_holes_csv,
    output_summary_csv,
    output_scatter_png,
    output_density_png,
):
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    if ignore_column in df.columns:
        df = df.drop(columns=[ignore_column])

    numeric_df = df.select_dtypes(include=[np.number]).copy()

    clean_df = numeric_df.dropna().copy()
    original_indices = clean_df.index.to_numpy()

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(clean_df)

    # find samples in sparce regions using Nearest Neighbors with k+1 neighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    kth_dist = distances[:, k]

    mean_dist = kth_dist.mean()
    std_dist = kth_dist.std()
    if std_dist == 0:
        zscores = np.zeros_like(kth_dist)
    else:
        zscores = (kth_dist - mean_dist) / std_dist

    sparse_mask = zscores >= zscore_threshold

    sparse_df = clean_df.copy()
    sparse_df["original_row_index"] = original_indices
    sparse_df["kth_neighbor_distance"] = kth_dist
    sparse_df["distance_zscore"] = zscores
    sparse_df["is_sparse_region"] = sparse_mask
    sparse_only = sparse_df[sparse_df["is_sparse_region"]].sort_values("kth_neighbor_distance", ascending=False)
    sparse_only.to_csv(output_sparse_csv, index=False)

    # do the actual PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    pca_df = pd.DataFrame({
        "pc1": X_pca[:, 0],
        "pc2": X_pca[:, 1],
        "original_row_index": original_indices,
        "kth_neighbor_distance": kth_dist,
        "distance_zscore": zscores,
        "is_sparse_region": sparse_mask,
    })

    plt.figure(figsize=(10, 8))
    plt.scatter(pca_df["pc1"], pca_df["pc2"], s=10, alpha=0.5, label="Points")
    sparse_plot = pca_df[pca_df["is_sparse_region"]]
    if len(sparse_plot) > 0:
        plt.scatter(
            sparse_plot["pc1"],
            sparse_plot["pc2"],
            s=25,
            alpha=0.9,
            marker="x",
            label="Sparse-region points",
        )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Projection of Dataset")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_scatter_png, dpi=200)
    plt.close()

    x = X_pca[:, 0]
    y = X_pca[:, 1]

    hist, xedges, yedges = np.histogram2d(x, y, bins=grid_bins)

    occupied_mask = hist > 0
    occupied_counts = hist[occupied_mask]

    density_threshold = np.percentile(occupied_counts, low_density_percentile)

    hole_bins = []

    for i in range(1, hist.shape[0] - 1):
        for j in range(1, hist.shape[1] - 1):
            center_count = hist[i, j]
            neighborhood = hist[i - 1:i + 2, j - 1:j + 2]

            occupied_neighbors = np.sum(neighborhood > 0)
            noncenter_occupied_neighbors = occupied_neighbors - (1 if center_count > 0 else 0)

            # Internal-gap heuristic:
            # surrounded by several occupied bins, but current bin is empty or very low density
            if noncenter_occupied_neighbors >= 5 and center_count <= density_threshold:
                x_center = (xedges[i] + xedges[i + 1]) / 2
                y_center = (yedges[j] + yedges[j + 1]) / 2
                hole_bins.append({
                    "bin_x_index": i,
                    "bin_y_index": j,
                    "pc1_center": x_center,
                    "pc2_center": y_center,
                    "bin_count": int(center_count),
                    "neighbor_occupied_count": int(noncenter_occupied_neighbors),
                })

    holes_df = pd.DataFrame(hole_bins)
    holes_df.to_csv(output_holes_csv, index=False)

    # Density plot
    plt.figure(figsize=(10, 8))
    plt.imshow(
        hist.T,
        origin="lower",
        aspect="auto",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
    )
    plt.colorbar(label="Bin count")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Density Grid")

    if len(holes_df) > 0:
        plt.scatter(
            holes_df["pc1_center"],
            holes_df["pc2_center"],
            s=40,
            marker="o",
            facecolors="none",
            linewidths=1.2,
            label="Candidate hole bins",
        )
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_density_png, dpi=200)
    plt.close()

    # Summary
    summary = pd.DataFrame([{
        "rows_used": len(clean_df),
        "numeric_features_used": clean_df.shape[1],
        "numeric_columns_used": ", ".join(clean_df.columns),
        "k": k,
        "zscore_threshold": zscore_threshold,
        "mean_kth_neighbor_distance": float(mean_dist),
        "std_kth_neighbor_distance": float(std_dist),
        "max_kth_neighbor_distance": float(kth_dist.max()),
        "num_sparse_points": int(sparse_mask.sum()),
        "fraction_sparse_points": float(sparse_mask.mean()),
        "pca_explained_variance_ratio_pc1": float(pca.explained_variance_ratio_[0]),
        "pca_explained_variance_ratio_pc2": float(pca.explained_variance_ratio_[1]),
        "pca_total_explained_variance_2d": float(pca.explained_variance_ratio_.sum()),
        "grid_bins": grid_bins,
        "low_density_percentile": low_density_percentile,
        "candidate_hole_bins": int(len(holes_df)),
    }])
    summary.to_csv(output_summary_csv, index=False)

    # Console summary
    print("=== Hole Detection Summary ===")
    print(f"File: {csv_path}")
    print(f"Rows used: {len(clean_df)}")
    print(f"Numeric features used: {clean_df.shape[1]}")
    print(f"Columns used: {list(clean_df.columns)}")
    print()
    print("=== Original Space Sparsity ===")
    print(f"k = {k}")
    print(f"Mean k-th NN distance: {mean_dist:.4f}")
    print(f"Std k-th NN distance: {std_dist:.4f}")
    print(f"Sparse points found: {int(sparse_mask.sum())}")
    print()
    print("=== PCA ===")
    print(f"Explained variance by PC1: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"Explained variance by PC2: {pca.explained_variance_ratio_[1]:.4f}")
    print(f"Total 2D explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    print()
    print("=== PCA Hole Grid ===")
    print(f"Grid bins per axis: {grid_bins}")
    print(f"Low-density percentile: {low_density_percentile}")
    print(f"Candidate hole bins found: {len(holes_df)}")
    print()
    print(f"Saved sparse points: {output_sparse_csv}")
    print(f"Saved hole bins: {output_holes_csv}")
    print(f"Saved summary: {output_summary_csv}")
    print(f"Saved scatter plot: {output_scatter_png}")
    print(f"Saved density plot: {output_density_png}")

    if len(holes_df) > 0:
        print("\nTop candidate hole bins:")
        print(holes_df.head(10).to_string(index=False))


find_space_holes_with_pca(
    csv_path="../../data/processed/merged_out.csv",
    ignore_column="brake_torque",
    k=5,
    zscore_threshold=2.5,
    grid_bins=60,
    low_density_percentile=10.0,
    output_sparse_csv="outputs/sparse_points.csv",
    output_holes_csv="outputs/pca_hole_bins.csv",
    output_summary_csv="outputs/space_hole_summary.csv",
    output_scatter_png="outputs/pca_scatter.png",
    output_density_png="outputs/pca_density.png",
)
