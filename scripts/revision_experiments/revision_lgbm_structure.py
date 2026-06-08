"""LightGBM tree structure statistics for revision diagnostics (shared)."""
from __future__ import annotations


def lgbm_tree_stats(model) -> dict:
    bo = model.booster_
    n_trees = bo.num_trees()
    try:
        tdf = bo.trees_to_dataframe()
        if "node_type" in tdf.columns:
            n_leaves = int((tdf["node_type"] == "Leaf").sum())
            n_internal = int((tdf["node_type"] != "Leaf").sum())
            depth_col = "depth" if "depth" in tdf.columns else "node_depth"
            max_depth = int(tdf.groupby("tree_index")[depth_col].max().max())
            split_rows = tdf[tdf["split_feature"].notna() & (tdf["split_feature"].astype(str) != "")]
        else:
            leaf_mask = tdf["split_feature"].isna()
            n_leaves = int(leaf_mask.sum())
            n_internal = int((~leaf_mask).sum())
            depth_col = "node_depth" if "node_depth" in tdf.columns else "depth"
            max_depth = int(tdf.groupby("tree_index")[depth_col].max().max())
            split_rows = tdf[tdf["split_feature"].notna()]
        split_counts = split_rows["split_feature"].value_counts()
        top_splits = ";".join([f"{a}:{b}" for a, b in split_counts.head(5).items()])
        total_splits = int(split_rows.shape[0])
        n_unique_split_feats = int(split_rows["split_feature"].nunique())
    except Exception as e:  # pragma: no cover
        n_leaves = n_internal = max_depth = total_splits = n_unique_split_feats = -1
        top_splits = f"parse_error:{e}"
    nt = max(int(n_trees), 1)
    avg_leaves = round(n_leaves / nt, 6) if n_leaves >= 0 else float("nan")
    tot_nodes = n_leaves + n_internal if n_leaves >= 0 and n_internal >= 0 else -1
    avg_nodes = round(tot_nodes / nt, 6) if tot_nodes >= 0 else float("nan")
    return {
        "num_trees": n_trees,
        "total_leaves": n_leaves,
        "total_internal_nodes": n_internal,
        "max_depth_estimate": max_depth,
        "total_split_count": total_splits,
        "num_features_used_by_trees": n_unique_split_feats if n_leaves >= 0 else -1,
        "top_split_features": top_splits,
        "avg_leaves_per_tree": avg_leaves,
        "total_nodes": tot_nodes if tot_nodes >= 0 else float("nan"),
        "avg_nodes_per_tree": avg_nodes,
    }
