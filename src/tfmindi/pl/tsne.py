"""t-SNE visualization functions with sequence logos."""

from __future__ import annotations

from typing import Any

import distinctipy as dp
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from anndata import AnnData

from tfmindi.pl._glyphs import draw_logo
from tfmindi.pl._utils import get_point_colors, render_plot
from tfmindi.types import Pattern


def _add_legend(ax, scatter, color_map: dict | None, color_by: str) -> None:
    """Attach a categorical legend, or a colorbar when the points are continuous.

    Parameters
    ----------
    ax
        Axes to attach the legend to.
    scatter
        The scatter artist, used as the colorbar mappable.
    color_map
        Value -> colour mapping for categorical data, or None for continuous data.
    color_by
        Column name, used as the legend or colorbar label.
    """
    if color_map is not None:
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=8, label=str(val))
            for val, color in color_map.items()
        ]
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc="upper left", title=color_by)
    else:
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(color_by)


def tsne(
    adata: AnnData,
    color_by: str = "leiden",
    obsm_key: str = 'X_tsne',
    alpha: float = 1.0,
    dot_size: float | None = None,
    show_legend: bool = True,
    plot_labels: bool = False,
    palette: dict | None = None,
    cmap: str = "tab20",
    fig_edge: int = 6,
    clean: bool = True,
    title: str | None = None,
    save_path: str | None = None,
    rasterize: bool = False,
    **kwargs,
) -> (dict, plt.Figure):
    """
    Visualize an AnnData object in t-SNE space as a scatter plot.

    Works for both seqlet-level and region-level AnnData (X_tsne in obsm).

    Parameters
    ----------
    adata : AnnData
        AnnData object with t-SNE coordinates.
    color_by : str, optional
        Column in adata.obs to use for colouring points. Default is 'leiden'.
    obsm_key : str or None, optional
        Key in adata.obsm containing the 2D embedding. If None, auto-detects
        'X_tsne' or 'TSNE'. Default is None.
    alpha : float, optional
        Transparency of scatter points. Default is 0.2.
    s : float or None, optional
        Marker size. If None, defaults to fig_edge**2 / 5. Default is None.
    show_legend : bool, optional
        Whether to display a legend outside the plot. Default is True.
    plot_labels : bool, optional
        Whether to overlay cluster name labels at centroid positions with
        a white background box. Default is False.
    palette : dict or None, optional
        Mapping of category label -> colour. If None, auto-generated.
        Default is None.
    cmap : str, optional
        Colormap name for categorical data. Default is 'tab20'.
    fig_edge : int, optional
        Width and height of the figure in inches. Default is 6.
    clean : bool, optional
        If True, removes axes borders, ticks, and axis labels. Default is False.
    title : str or None, optional
        Plot title. If None, defaults to "{obsm_key} embedding with {color_by} colouring".
    rasterize : bool, optional
        If True, the scatter points are rasterized while text, axes and legend
        remain vector. Useful for keeping SVG/PDF exports small. Default is False.
    **kwargs
        Additional arguments passed to render_plot().

    Returns
    -------
    dict
        The palette used for colouring, mapping category label -> colour.
    """
    
    if dot_size is None:
        dot_size = fig_edge ** 2 / 5
 
    # --- build plot df ------------------------------------------------------
    coords = adata.obsm[obsm_key]
    cluster_col = adata.obs[color_by]
    if isinstance(cluster_col.dtype, pd.CategoricalDtype):
        cluster_col = cluster_col.astype(object)
    cluster_col = cluster_col.fillna("NA").astype(str)
 
    df = pd.DataFrame({
        "x":       coords[:, 0],
        "y":       coords[:, 1],
        "cluster": cluster_col,
    })
    centroids = df.groupby("cluster")[["x", "y"]].mean()
 
    # --- palette ------------------------------------------------------------
    if not palette:
        categories = sorted(df["cluster"].unique())
        colors = list(dp.get_colors(len(categories)))
        if len(colors) < len(categories):
            colors = list(itertools.islice(itertools.cycle(colors), len(categories)))
        palette = dict(zip(categories, colors, strict=True))

    # --- scatter ------------------------------------------------------------
    n_cols  = len(set(df["cluster"])) // (4 * fig_edge) + 1
    legend_width = 2 * n_cols

    fig, ax = plt.subplots(figsize=(fig_edge + legend_width, fig_edge))
    g = sns.scatterplot(
        x=df["x"], y=df["y"],
        s=dot_size, hue=df["cluster"],
        palette=palette,
        alpha=alpha,
        ec=None,
        legend=show_legend,
        rasterized=rasterize,
        ax=ax,
    )
    g.set_aspect('equal')

    # --- legend -------------------------------------------------------------
    if show_legend:
        handles, labels = g.get_legend_handles_labels()
        label_handle = dict(zip(labels, handles, strict=False))
        ordered_labels = [l for l in palette if l in label_handle]
        ax.legend(
            [label_handle[l] for l in ordered_labels],
            ordered_labels,
            loc="upper left", bbox_to_anchor=(1, 1),
            markerscale=12 / dot_size ** 0.5,
            ncol=n_cols,
            title=color_by,
        )

    # --- centroid labels ----------------------------------------------------
    if plot_labels:
        for cluster, (x, y) in centroids.iterrows():
            ax.text(x, y, cluster, fontsize=7, weight="bold",
                     ha="center", va="center", color="black",
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5})

    # --- clean up -----------------------------------------------------------
    if clean:
        sns.despine(bottom=True, left=True, ax=ax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")

    ax.set_title(title if title else f"{obsm_key} embedding coloured by {color_by}")

    # --- render -------------------------------------------------------------
    render_kwargs = {
        "width": fig_edge + legend_width,
        "height": fig_edge,
        "save_path": save_path,
        **kwargs,
    }

    return palette, render_plot(fig, **render_kwargs)


def tsne_logos(
    adata: AnnData,
    patterns: dict[str, Pattern | None] | None = None,
    color_by: str = "leiden",
    patterns_by: str = "leiden",
    logo_width: float = 1.0,
    logo_height: float = 0.8,
    alpha: float = 0.2,
    s: float = 2,
    ic_threshold: float = 0.2,
    min_nucleotides: int = 4,
    min_seqlets: int = 10,
    show_cluster_labels: bool = True,
    show_legend: bool = True,
    gray_background: bool = True,
    cmap: str = "tab20",
    **kwargs,
) -> plt.Figure | None:  # type: ignore[return]
    """
    Visualize seqlet clusters in t-SNE space with sequence logos at cluster centroids.

    Use :func:`tfmindi.pl.tsne` instead for a plain scatter plot without logos.

    Parameters
    ----------
    adata
        AnnData object with t-SNE coordinates and cluster assignments.
        Must contain adata.obsm["X_tsne"].
    patterns
        Dictionary mapping cluster IDs to Pattern objects with PWMs.
    color_by
        Column in adata.obs to use for coloring points.
    patterns_by
        Categorical columns in adata.obs on which patterns were generated.
    logo_width
        Width of sequence logos relative to plot coordinates.
    logo_height
        Height of sequence logos relative to plot coordinates.
    alpha
        Transparency of scatter points.
    s
        Size of scatter points.
    ic_threshold
        Information content threshold for logo trimming.
    min_nucleotides
        Minimum number of nucleotides required after trimming to show logo.
        Patterns with fewer nucleotides will be skipped to avoid showing noisy logos.
    min_seqlets
        Minimum number of seqlets required in a cluster to display its logo.
        Clusters with fewer seqlets will be skipped to avoid showing weak motifs from small clusters.
    show_cluster_labels
        Whether to show cluster ID labels.
    show_legend
        Whether to show the legend (default: True).
    gray_background
        Whether to use gray background for all scatter points to improve logo readability.
        When True, all points are colored gray and no legend is shown.
    cmap
        Colormap name for categorical data (default: "tab20").
        Any valid matplotlib colormap name (e.g., "viridis", "plasma", "Set1").
    **kwargs
        Additional arguments passed to render_plot() for styling and display options.
        Common options include width, height, title, xlabel, ylabel, show, save_path.

    Returns
    -------
    matplotlib.Figure or None
        Figure with t-SNE plot and optional sequence logos, or None if show=True.

    Examples
    --------
    >>> import tfmindi as tm
    >>> # After clustering and pattern creation - full plot with logos
    >>> tm.pl.tsne_logos(adata, patterns, color_by="predicted_5.0_predicted_family", width=12, height=10)
    >>>
    >>> # Publication plot with custom styling
    >>> tm.pl.tsne_logos(adata, patterns, width=30, height=30, title="My Plot", show=False, save_path="plot.png")
    """
    # Check required data for logo plotting
    if "X_tsne" not in adata.obsm:
        raise ValueError("t-SNE coordinates not found. Run tm.tl.embed_and_cluster() first.")
    if patterns is None:
        raise ValueError("patterns parameter is required.")
    if patterns_by not in adata.obs:
        raise ValueError(f"patterns_by={patterns_by} not in adata.obs")
    if len(set(adata.obs[patterns_by]) & set(patterns.keys())) == 0:
        raise ValueError(f"adata.obs['{patterns_by}'] does not match with patterns.")
    if not isinstance(adata.obs, pd.DataFrame):
        raise ValueError(f"adata.obs is expected to be a pd.DataFrame (not {type(adata.obs)})")

    # Get t-SNE coordinates
    tsne_coords = adata.obsm["X_tsne"]
    x_coords = tsne_coords[:, 0]
    y_coords = tsne_coords[:, 1]

    # Handle gray background option
    if gray_background:
        point_colors = "gray"
        color_map = None
    else:
        point_colors, color_map = get_point_colors(adata, color_by, cmap)
        color_column = color_by

        # Filter color map to only include values present in current data
        if color_map is not None:
            color_map = {k: color_map[k] for k in adata.obs[color_column].unique()}

    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(x_coords, y_coords, c=point_colors, alpha=alpha, s=s)

    # Add logos at cluster centroids. One grouping pass instead of a boolean scan of the
    # whole column per cluster.
    for cluster_id, positions in adata.obs.groupby(patterns_by, observed=True).indices.items():
        assert isinstance(cluster_id, str)
        if cluster_id in patterns:
            # Skip clusters with too few seqlets
            if len(positions) < min_seqlets:
                continue

            cluster_x = x_coords[positions].mean()
            cluster_y = y_coords[positions].mean()

            pattern = patterns[cluster_id]
            if pattern is None:
                continue
            _add_logo_to_plot(
                ax,
                pattern,
                cluster_x,
                cluster_y,
                logo_width,
                logo_height,
                ic_threshold,
                min_nucleotides,
                cluster_id,
                show_cluster_labels,
            )

    # Add legend if requested (skip when using gray background)
    if show_legend and not gray_background:
        _add_legend(ax, scatter, color_map, color_by)

    # Set default values for render_plot, but allow kwargs to override
    render_kwargs: dict[str, Any] = {
        "xlabel": "t-SNE 1",
        "ylabel": "t-SNE 2",
        "title": "Seqlet Clusters",
        **kwargs,  # Allow user kwargs to override defaults
    }

    return render_plot(fig, **render_kwargs)


def _add_logo_to_plot(
    ax: plt.Axes,  # type: ignore[no-untyped-def]
    pattern: Pattern,
    x: float,
    y: float,
    width: float,
    height: float,
    ic_threshold: float,
    min_nucleotides: int,
    cluster_id: str,
    show_label: bool,
) -> None:
    """Add a sequence logo to the plot at specified coordinates."""
    # Trim pattern based on information content
    ic = pattern.ic()
    start_idx, end_idx = pattern.ic_trim(ic_threshold)
    if start_idx == end_idx:  # If no high-IC region found, use full pattern
        start_idx, end_idx = 0, len(pattern.ppm)

    # Extract trimmed PWM
    trimmed_ppm = pattern.ppm[start_idx:end_idx]
    trimmed_ic = ic[start_idx:end_idx]

    # Skip if pattern is too short or empty
    if len(trimmed_ppm) == 0 or len(trimmed_ppm) < min_nucleotides:
        return

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    axins = inset_axes(ax, width=width, height=height, bbox_to_anchor=(x, y), bbox_transform=ax.transData, loc="center")
    draw_logo(axins, trimmed_ppm * trimmed_ic[:, None])
    axins.set_axis_off()
    if show_label:
        ax.text(x, y - height / 2 - 0.1, f"{cluster_id}", ha="center", va="top", fontsize=8, fontweight="bold")
