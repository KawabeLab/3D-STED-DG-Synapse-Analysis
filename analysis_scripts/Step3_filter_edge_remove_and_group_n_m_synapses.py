# %%
# ==========
# import
# ==========
from pathlib import Path
import logging
import datetime
from typing import Any, Tuple, List, Dict, Optional
from dataclasses import dataclass
import yaml
from collections import deque

import numpy as np
import pandas as pd

from utils import _to_windows_long_path, _sanitize_path_text, _count_col_sort_key, setup_logging, _file_sort_key, alert_warning, _sample_id_from_name

# ==========
# Load Config
# ==========
with open(_to_windows_long_path("config.yaml"),mode="r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# ==========
# Log
# ==========
logger = logging.getLogger(__name__)
time_dt = datetime.datetime.now()
time_str = time_dt.strftime("%Y%m%d-%H%M%S")
outputs_root = Path(_sanitize_path_text(config["General"]["outputs_root"]))
output_dir = outputs_root / f"Step3_results_{time_str}"
output_dir.mkdir(exist_ok=True,parents=True)
setup_logging(log_file=_to_windows_long_path(output_dir/f"Step3_{time_str}.log"))

###################
# DEFINE FUNCTION
###################

# ==========
# Filter
# ==========

# Intensity
def _compress_int_list_to_ranges(nums: List[int]) -> str:
    """Compress integer row numbers into range text."""
    if not nums:
        return ""
    nums2 = sorted([int(x) for x in nums])
    ranges = []
    start = prev = nums2[0]
    for n in nums2[1:]:
        if n == prev + 1:
            prev = n
            continue
        if start == prev:
            ranges.append(f"{start}")
        else:
            ranges.append(f"{start}-{prev}")
        start = prev = n
    if start == prev:
        ranges.append(f"{start}")
    else:
        ranges.append(f"{start}-{prev}")
    return ", ".join(ranges)

def is_AIVIA_intensity_outlier_rows_col_name(col_name:str) -> bool:
    """Return whether a column is checked by the intensity-outlier filter.

    Select names containing ``FromAIVIA_`` and Max, Mean, or Min Intensity,
    as well as names containing ``Std. Dev. Intensity``. Names containing
    ``Ratio (Ch2/Ch1) - `` or ``Want`` are excluded. Matching is case-sensitive.
    """
    if ("Ratio (Ch2/Ch1) - " in col_name):
        return False
    if ("Want" in col_name):
        return False
    if ("FromAIVIA_" in col_name):
        if (("Max Intensity" in col_name) or 
        ("Mean Intensity" in col_name) or 
        ("Min Intensity" in col_name)):
            return True
    if ("Std. Dev. Intensity" in col_name):
        return True
    return False

def keep_mask_intensity_outlier_rows(df: pd.DataFrame) -> pd.Series:
    """Return a keep mask for the AIVIA intensity-outlier check.

    The returned Series is a keep mask aligned to ``df.index``:
    ``True`` means the candidate row is kept, and ``False`` means the row is
    excluded by this filter.

    Target columns are selected by ``is_AIVIA_intensity_outlier_rows_col_name``:
    Max, Mean, and Min Intensity names containing ``FromAIVIA_``, and
    ``Std. Dev. Intensity`` names with or without ``FromAIVIA_``. Ratio columns
    and ``Want`` columns are ignored.

    A row is excluded when any target column without ``Min Intensity`` is
    exactly ``0``, or any target column containing ``Min Intensity`` is exactly
    ``65535``. Missing or non-numeric values are coerced to NaN and do not
    themselves trigger exclusion; they are not separately logged. If no target
    columns are found, all rows are kept.

    Args:
        df: Step2 DataFrame containing intensity measurements, including the
            original values preserved in ``FromAIVIA_`` columns.

    Returns:
        Boolean Series with the same index as ``df``. ``True`` means keep.

    Raises:
        ValueError: If ``df`` is ``None``.
    """
    if df is None:
        raise ValueError("df must not be None.")

    mask = pd.Series(False, index=df.index)
    
    target_cols = []
    for c in df.columns:
        sc = str(c)
        if is_AIVIA_intensity_outlier_rows_col_name(col_name=sc):
            target_cols.append(c)
        
    intensity_cols = [c for c in target_cols if ("Intensity" in str(c)) and ("Min Intensity" not in str(c))]
    min_intensity_cols = [c for c in target_cols if ("Min Intensity" in str(c))]

    if (not intensity_cols) and (not min_intensity_cols):
        logger.info("keep_mask_intensity_outlier_rows: no target columns → skipped")
        return ~mask
    logger.info(f"keep_mask_intensity_outlier_rows: {intensity_cols=}, {min_intensity_cols=}")

    
    for c in intensity_cols:
        s = pd.to_numeric(df[c], errors='coerce')
        mask = mask | (s == 0)
    for c in min_intensity_cols:
        s = pd.to_numeric(df[c], errors='coerce')
        mask = mask | (s == 65535)

    rows = list(df.index[mask])

    try:
        rows_1based = [int(i) + 1 for i in rows]
    except Exception:
        rows_1based = [str(i) for i in rows]

    if rows_1based:
        try:
            row_ranges = _compress_int_list_to_ranges(rows_1based)
        except Exception:
            row_ranges = ", ".join([str(x) for x in rows_1based])
        logger.info(f"keep_mask_intensity_outlier_rows: {len(rows_1based)} rows excluded (rows: {row_ranges})")
    else:
        logger.info("keep_mask_intensity_outlier_rows: 0 rows excluded.")

    return ~mask



# Ellipsoid Shortest
Ellipsoid_Shortest = "Meshes.Ellipsoid Shortest Axis Length"
def _target_columns(df: pd.DataFrame) -> List[str]:
    """Return column names used for Shortest Axis threshold checks.

    Args:
        df: DataFrame to inspect.

    Returns:
        Columns that start with "Ch" and contain Ellipsoid_Shortest, or columns that
        start with Ellipsoid_Shortest. Ratio columns are excluded.
    """
    return [
        column
        for column in df.columns
        if (
            (column.startswith("Ch") and Ellipsoid_Shortest in column)
            or column.startswith(Ellipsoid_Shortest)
        )
        and not column.startswith("Ratio (Ch2/Ch1)")
    ]

def keep_mask_rows_below_shortest_axis_threshold(
    df: pd.DataFrame, threshold: float
) -> pd.Series:
    """Return a keep mask for the Ellipsoid Shortest Axis threshold check.

    The returned Series is a keep mask aligned to ``df.index``:
    ``True`` means the candidate row is kept, and ``False`` means the row is
    excluded by this filter.

    A row is excluded when any target Shortest Axis column has a numeric value
    below ``threshold``. Missing or non-numeric values are coerced to NaN and
    do not themselves trigger exclusion. The log reports aggregate input,
    kept, and excluded row counts, without a separate count of missing values.

    Args:
        df: Step2 DataFrame containing Ch1/Ch2 Ellipsoid Shortest Axis columns.
        threshold: Numeric inclusive lower bound in µm. Rows with values below
            this threshold are excluded. ``None`` is not a supported setting
            for disabling this filter; no skip branch is implemented.

    Returns:
        Boolean Series with the same index as ``df``. ``True`` means keep.

    Raises:
        ValueError: If ``df`` is ``None``.
        KeyError: If no target Shortest Axis columns are found.
    """
    if df is None:
        raise ValueError("df must not be None.")

    target_columns = _target_columns(df)

    if not target_columns:
        raise KeyError(
            f"No target columns found for Ellipsoid Shortest Axis filter. "
            f"Expected columns containing: {Ellipsoid_Shortest!r}"
        )
    
    values = df[target_columns].apply(pd.to_numeric, errors="coerce")
    keep_mask = (values.isna() | values.ge(threshold)).all(axis=1)

    logger.info(
        "keep mask shortest axis DataFrame rows: threshold=%s target_columns=%s "
        "input_rows=%d kept_rows=%d excluded_rows=%d",
        threshold,
        target_columns,
        len(df),
        int(keep_mask.sum()),
        int((~keep_mask).sum()),
    )

    return keep_mask


# Distance Filter
def keep_mask_rows_by_distance_range(
    df: pd.DataFrame,
    min_distance_inclusive: float,
    max_distance_inclusive: float,
) -> pd.Series:
    """Return a keep mask for in-range or missing ``Distance`` values.

    The returned Series is a keep mask aligned to ``df.index``:
    ``True`` means the candidate row is kept, and ``False`` means the row is
    excluded by this filter.

    Rows with missing or non-numeric ``Distance`` values are kept. If both
    bounds are ``None``, all rows are kept. This function has no option to
    exclude missing or non-numeric distance values.

    Args:
        df: Step2 DataFrame. It must contain a ``Distance`` column.
        min_distance_inclusive: Inclusive lower bound for ``Distance``. If
            ``None``, no lower bound is applied.
        max_distance_inclusive: Inclusive upper bound for ``Distance``. If
            ``None``, no upper bound is applied.

    Returns:
        Boolean Series with the same index as ``df``. ``True`` means keep.

    Raises:
        ValueError: If ``df`` is ``None`` or if the lower bound is greater than
            or equal to the upper bound.
        KeyError: If ``df`` does not contain a ``Distance`` column.
    """
    
    if df is None:
        raise ValueError("df must not be None.")
    if "Distance" not in df.columns:
        raise KeyError("DataFrame must contain a 'Distance' column.")
    if min_distance_inclusive is None and max_distance_inclusive is None:
        logger.warning("keep_mask_rows_by_distance_range: min distance and max distance are None.")
        return pd.Series(True,index=df.index)
    if min_distance_inclusive is None:
        min_distance_inclusive = - np.inf
    if max_distance_inclusive is None:
        max_distance_inclusive = np.inf

    if min_distance_inclusive >= max_distance_inclusive:
        raise ValueError(
            "min_distance_inclusive must be less than max_distance_inclusive."
        )

    distance_values = pd.to_numeric(df["Distance"], errors="coerce")

    keep_mask = (
        (
            (min_distance_inclusive <= distance_values)
            & (distance_values <= max_distance_inclusive)
        )
        | distance_values.isna()
    )

    logger.info(
        "keep mask distance DataFrame rows: "
        "min_distance_inclusive=%s max_distance_inclusive=%s "
        "input_rows=%d kept_rows=%d excluded_rows=%d",
        min_distance_inclusive,
        max_distance_inclusive,
        len(df),
        int(keep_mask.sum()),
        int((~keep_mask).sum()),
    )

    return keep_mask



#  
# ==========
# ImageInfo
# ==========
ImageInfo = config["General"]["ImageInfo"]

PIXEL_SIZE_X_UM = float(ImageInfo["pixel_size_um_per_px"]["x"])
PIXEL_SIZE_Y_UM = float(ImageInfo["pixel_size_um_per_px"]["y"])
PIXEL_SIZE_Z_UM = float(ImageInfo["pixel_size_um_per_px"]["z"])
IMG_W_PX = float(ImageInfo["image_pixels"]["x"])
IMG_H_PX = float(ImageInfo["image_pixels"]["y"])
IMG_D_PX = float(ImageInfo["image_pixels"]["z"])
logger.info(f"{PIXEL_SIZE_X_UM=}, {PIXEL_SIZE_Y_UM=}, {PIXEL_SIZE_Z_UM=}, {IMG_W_PX=}, {IMG_H_PX=}, {IMG_D_PX=}")


# ==========
# Edge Config
# ==========
EDGE_THRESHOLD_PX = float(config["Step3"]["edge_threshold_px"])

X_LOWER = PIXEL_SIZE_X_UM * EDGE_THRESHOLD_PX
X_UPPER = IMG_W_PX * PIXEL_SIZE_X_UM - PIXEL_SIZE_X_UM * EDGE_THRESHOLD_PX
Y_LOWER = PIXEL_SIZE_Y_UM * EDGE_THRESHOLD_PX
Y_UPPER = IMG_H_PX * PIXEL_SIZE_Y_UM - PIXEL_SIZE_Y_UM * EDGE_THRESHOLD_PX
Z_LOWER = PIXEL_SIZE_Z_UM * EDGE_THRESHOLD_PX
Z_UPPER = IMG_D_PX * PIXEL_SIZE_Z_UM - PIXEL_SIZE_Z_UM * EDGE_THRESHOLD_PX
logger.info(f"{X_LOWER=}, {X_UPPER=}, {Y_LOWER=}, {Y_UPPER=}, {Z_LOWER=}, {Z_UPPER=}")


# ==========
# Edge Remove
# ==========
def _edge_sides_series_for_channel(df: pd.DataFrame, ch_prefix: str, restrict_sides: set | None = None):
    """Return a dictionary of per-side Boolean masks for one channel.

    A mask is True where the bounding box extends beyond that side's boundary;
    equality to the boundary is not flagged. Sides outside ``restrict_sides``
    are set to False. Return None and log an error if a required column is absent.
    """
    bw_col = f"{ch_prefix} Meshes.Bounding Width (µm)"
    bh_col = f"{ch_prefix} Meshes.Bounding Height (µm)"
    bd_col = f"{ch_prefix} Meshes.Bounding Depth (µm)"
    cx_col = f"{ch_prefix} Meshes.Centroid X (µm)"
    cy_col = f"{ch_prefix} Meshes.Centroid Y (µm)"
    cz_col = f"{ch_prefix} Meshes.Centroid Z (µm)"
    required = [bw_col, bh_col, bd_col, cx_col, cy_col, cz_col]
    if not all(col in df.columns for col in required):
        logger.error("The column required for Edge Remove is missing.")
        return None

    bw = df[bw_col]; bh = df[bh_col]; bd = df[bd_col]
    cx = df[cx_col]; cy = df[cy_col]; cz = df[cz_col]

    series_dict = {}
    series_dict['XL'] = (cx - bw/2 < X_LOWER)
    series_dict['XU'] = (cx + bw/2 > X_UPPER)
    series_dict['YL'] = (cy - bh/2 < Y_LOWER)
    series_dict['YU'] = (cy + bh/2 > Y_UPPER)
    series_dict['ZL'] = (cz - bd/2 < Z_LOWER)
    series_dict['ZU'] = (cz + bd/2 > Z_UPPER)

    if restrict_sides is not None:
        for key in list(series_dict.keys()):
            if key not in restrict_sides:
                series_dict[key] = pd.Series(False, index=df.index)

    return series_dict


# ==========
# n vs m (pre_post)
# ==========
def parse_mesh_id(mesh_name: Any) -> int:
    """Extracts a numeric mesh ID from an object name.

    Args:
        mesh_name: Object name such as ``"Mesh 15"``. Non-string values are
            converted to strings unless they are missing values.

    Returns:
        The first consecutive digit sequence in ``mesh_name``, converted to int.

    Raises:
        ValueError: If ``mesh_name`` is missing or does not contain an integer.
    """
    import re

    if pd.isna(mesh_name):
        raise ValueError("Mesh name is NaN")
    m = re.search(r"(\d+)", str(mesh_name))
    if not m:
        raise ValueError(f"Cannot parse mesh id from: {mesh_name}")
    return int(m.group(1))

@dataclass(frozen=True)
class SynapseInfo:
    """Information for one pre-post row in the synapse table.

    Each instance represents one row from the input DataFrame, where one Ch1 object
    is paired with one Ch2 object.

    Attributes:
        index: Input DataFrame index converted to int.
        pre_label: Numeric mesh label parsed from ``Ch1 Object name``.
        post_label: Numeric mesh label parsed from ``Ch2 Object name``.
    """

    index: int          # Input DataFrame index converted to int; not an Excel row number.
    pre_label: int
    post_label: int

def load_synapse_infos(df: pd.DataFrame) -> List[SynapseInfo]:
    """Build synapse row objects from an input DataFrame.

    Each row represents one pre-post pair. The function reads ``Ch1 Object name``
    and ``Ch2 Object name`` and converts the DataFrame index to int. Coordinates
    and ``Distance`` are neither read nor validated here. The optional
    ``source_file`` column is used only to label the log message.

    Args:
        df: Synapse candidate DataFrame, normally a per-image subset of the
            Step2 CSV data, with index values convertible to int.

    Returns:
        A list of ``SynapseInfo`` objects in DataFrame iteration order.

    Raises:
        KeyError: If a required object-name column is missing when reading a row.
        ValueError: If an object name is missing or contains no digits, or if a
            row index cannot be converted to int.
    """
    synapses: List[SynapseInfo] = []

    for idx, row in df.iterrows():
        try:
            pre_name = row["Ch1 Object name"]
            post_name = row["Ch2 Object name"]
            pre_label = parse_mesh_id(pre_name)
            post_label = parse_mesh_id(post_name)

            synapses.append(
                SynapseInfo(
                    index=int(idx),
                    pre_label=pre_label,
                    post_label=post_label,
                )
            )
        except KeyError as e:
            raise KeyError(f"Missing expected column in DataFrame: {e}") from e
        except Exception as e:
            raise ValueError(f"Row {idx}: invalid synapse data: {e}") from e

    key = str(df["source_file"].unique()[0]) if ("source_file" in df.columns and len(df["source_file"].unique())==1) else "Unknown"
    logger.info(f"[{key}] Load {len(synapses)} lines.")
    return synapses


@dataclass(frozen=True)
class SynapseGroup:
    """Connected group of pre-post synapse rows.

    Rows are grouped when they share at least one pre label or one post label,
    which represents one connected pre-post synapse component.

    Attributes:
        syn_group_id: Sequential group ID assigned by ``group_synapses``.
        members: Synapse rows that belong to this connected component.
        types: ``"1-to-1"`` for a component containing one row, or ``"multi"``
            for a component containing more than one row.
    """

    syn_group_id: int
    members: List[SynapseInfo]
    types: str

    @property
    def pre_labels(self) -> List[int]:
        """Returns sorted unique pre mesh labels in this group."""
        return sorted(list({s.pre_label for s in self.members}))

    @property
    def post_labels(self) -> List[int]:
        """Returns sorted unique post mesh labels in this group."""
        return sorted(list({s.post_label for s in self.members}))
    
    @property
    def indices(self) -> List[int]:
        """Returns sorted original row indices for this group."""
        return sorted([s.index for s in self.members])

def group_synapses(synapses: List[SynapseInfo]) -> List[SynapseGroup]:
    """Groups synapse rows by connected pre-post labels.

    This treats each ``SynapseInfo`` row as an edge between one pre mesh and one
    post mesh. Rows are in the same group if they are connected through shared
    pre labels or shared post labels. The implementation uses BFS over row
    positions, not the original DataFrame indices, so duplicated DataFrame
    indices do not collapse rows.

    Args:
        synapses: Synapse rows to group.

    Returns:
        A list of connected synapse groups. Group IDs are assigned in ascending
        order of the internal row positions.
    """
    if not synapses:
        return []

    # 1. Build adjacency maps
    pre_map: Dict[int, List[int]] = {}
    post_map: Dict[int, List[int]] = {}
    
    # Use positions as internal node IDs so duplicate DataFrame indices cannot collapse rows.
    idx_to_syn = dict(enumerate(synapses))
    all_indices = set(idx_to_syn.keys())

    for i, s in enumerate(synapses):
        if s.pre_label not in pre_map:
            pre_map[s.pre_label] = []
        pre_map[s.pre_label].append(i)

        if s.post_label not in post_map:
            post_map[s.post_label] = []
        post_map[s.post_label].append(i)

    # 2. Find connected components (BFS)
    visited: set[int] = set()
    syn_groups: List[SynapseGroup] = []
    group_counter = 0

    sorted_indices = sorted(list(all_indices))

    for start_idx in sorted_indices:
        if start_idx in visited:
            continue
        
        # Start new component
        component_members: List[SynapseInfo] = []
        queue = deque([start_idx])
        visited.add(start_idx)

        while queue:
            curr_idx = queue.popleft()
            syn = idx_to_syn[curr_idx]
            component_members.append(syn)

            # Neighbors via pre_label
            for neighbor in pre_map.get(syn.pre_label, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
            
            # Neighbors via post_label
            for neighbor in post_map.get(syn.post_label, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        # Create group
        component_members.sort(key=lambda s: s.index)
        types = "multi" if len(component_members) > 1 else "1-to-1"
        syn_groups.append(SynapseGroup(syn_group_id=group_counter, members=component_members,types=types))
        group_counter += 1
    logger.info(f"Loaded {len(synapses)} lines -> Formed {len(syn_groups)} groups")
    return syn_groups


def add_n_m_column_and_count(df:pd.DataFrame,source_file_order: List[str]) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Assign n:m pre/post labels to synapse groups and count labels per source file."""
    df_copy = df.copy()
    count_list = []
    add_id_dict, add_label_dict = dict(), dict()
    for source in source_file_order:
        sub_df = df_copy[df_copy["source_file"] == source]
        n_row = len(sub_df)
        if n_row == 0:
            raise ValueError(f"0-row images found: {source}")
        if len(sub_df["Genotype"].unique()) == 1:
            genotype = sub_df["Genotype"].unique()[0]
        else:
            raise ValueError
        synapses = load_synapse_infos(df=sub_df)
        group_synapses_list = group_synapses(synapses)

        prepost_label_list = []
        
        for grp_syn in group_synapses_list:
            label = f"{len(grp_syn.pre_labels)}_{len(grp_syn.post_labels)}"
            if len(grp_syn.pre_labels) > 9 or len(grp_syn.post_labels) > 9:
                logger.warning("Group contains at least 10 pre or post objects: source_file=%s, group_synapse_id=%d, "
                "pre_labels=%s, n_pre=%d, post_labels=%s, n_post=%d",
                source,grp_syn.syn_group_id,
                grp_syn.pre_labels,len(grp_syn.pre_labels),grp_syn.post_labels,len(grp_syn.post_labels)
                )
            prepost_label_list.append(label)

            for ind in grp_syn.indices:
                add_id_dict[ind] = grp_syn.syn_group_id
                add_label_dict[ind] = label
        
        prepost_label_Series = pd.Series(prepost_label_list)
        n_synapse = len(prepost_label_Series)

        row = {
            "source_file": source,
            "Genotype": genotype,
            # "n_row": n_row,
            "n_synapse": n_synapse,
        }

        counts, props = pd.Series(), pd.Series()

        counts = prepost_label_Series.value_counts()
        # props = prepost_label_Series.value_counts(normalize=True)

        for label, value in counts.items():
            row[str(label)] = int(value)

        for label, value in props.items():
            row[f"{label}_Proportion"] = float(value)

        count_list.append(row)
    result_df = pd.DataFrame(index=df_copy.index)
    result_df["synapse_group_id"] = df_copy.index.map(add_id_dict)
    result_df["n vs m (pre_post)"] = df_copy.index.map(add_label_dict)

    count_df = pd.DataFrame(count_list).fillna(0)
    count_col = list(set(count_df.columns) - set(["source_file", "Genotype","n_synapse"]))
    count_columns_order = ["source_file", "Genotype","n_synapse"] + sorted(count_col,key=_count_col_sort_key)

    count_df = count_df.loc[:, count_columns_order]
    return result_df, count_df




# ==========
# Save 
# ==========
def _check_argument(dfs:List[pd.DataFrame|None], df_dicts:List[Dict[str,pd.DataFrame]|None]):
    """Return True when no non-empty data is available to save."""
    if (all(df is None for df in dfs) 
        and all(df_dict is None for df_dict in df_dicts)):
        logger.error("Please select at least one piece of data to save.")
        return True
    
    df_list = [df for df in dfs if df is not None]
    for df_dict in df_dicts:
        if df_dict is not None:
            df_list += [df for df in df_dict.values()]
    if all(df.empty for df in df_list):
        logger.error("All data is empty.")
        return True
    return False

def make_control_experiment_df(df:pd.DataFrame) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Split a DataFrame into Control and Experiment subsets."""
    assert "Genotype" in df.columns
    ctrl_df = df[df["Genotype"] == "Control"].copy().reset_index(drop=True)
    exp_df = df[df["Genotype"] == "Experiment"].copy().reset_index(drop=True)
    return ctrl_df, exp_df

def save_control_experiment_csv(df:pd.DataFrame, output_subdir:Path, base_name:str):
    """Save control-only, experiment-only, and side-by-side CSV outputs.

    The combined CSV aligns the two groups by their reset row indices; it does
    not match samples or establish statistical pairing between groups.
    """
    ctrl_df, exp_df = make_control_experiment_df(df=df)
    ctrl_df = ctrl_df.add_suffix("_C")
    exp_df = exp_df.add_suffix("_E")
    saved_csv:List[str] = []
    if not ctrl_df.empty:
        ctrl_df.to_csv(_to_windows_long_path(output_subdir/f"CtrlOnly_{base_name}.csv"),index=False)
        saved_csv.append("CtrlOnly")
    if not exp_df.empty:
        exp_df.to_csv(_to_windows_long_path(output_subdir/f"ExpOnly_{base_name}.csv"),index=False)
        saved_csv.append("ExpOnly")
    All_df_list = []
    for col in df.columns:
        ctrl_series = ctrl_df[f"{col}_C"]
        All_df_list.append(ctrl_series)
        exp_series = exp_df[f"{col}_E"]
        All_df_list.append(exp_series)
    All_df = pd.concat(All_df_list, axis=1)
    if not All_df.empty:
        All_df.to_csv(_to_windows_long_path(output_subdir/f"All_{base_name}.csv"),index=False)
        saved_csv.append("All")
    if len(saved_csv) > 0:
        logger.info(f"Saved csv. {'/'.join(saved_csv)}.  {base_name}, Ctrl rows={len(ctrl_df)}, Ctrl cols={len(ctrl_df.columns)}, Exp rows={len(exp_df)}, Exp cols={len(exp_df.columns)}")
    else:
        logger.warning(f"Not found data to save: {base_name}")

def save_control_experiment_excel(output_dir:Path,
                                  base_name:str,
                                raw_df:Optional[pd.DataFrame] = None,
                                filtered_df:Optional[pd.DataFrame] = None,
                                edge_rem_df:Optional[pd.DataFrame] = None,
                                removed_by_edge:Optional[pd.DataFrame] = None,
                                three_face_dict:Optional[Dict[str,pd.DataFrame]] = None,
                                removed_by_three_face_dict:Optional[Dict[str,pd.DataFrame]] = None,
                                three_face_number_summary:Optional[pd.DataFrame] = None,
                                  ):
    """Save control/experiment Excel sheets for the requested result datasets."""
    if _check_argument(dfs=[raw_df, filtered_df, edge_rem_df, removed_by_edge, three_face_number_summary], df_dicts=[three_face_dict, removed_by_three_face_dict]):
        return

    output_excel_path = output_dir / f"{base_name}.xlsx"
    saved_sheet:List[str] = []
    with pd.ExcelWriter(_to_windows_long_path(str(output_excel_path)), engine="openpyxl") as writer:
        # Raw
        if raw_df is not None:
            raw_ctrl_df, raw_exp_df = make_control_experiment_df(df=raw_df)
            if not raw_ctrl_df.empty:
                raw_ctrl_df.to_excel(writer, sheet_name="Raw_Ctrl", index=False)
                saved_sheet.append("Raw_Ctrl")
            if not raw_exp_df.empty:
                raw_exp_df.to_excel(writer, sheet_name="Raw_Exp", index=False)
                saved_sheet.append("Raw_Exp")
        # Filter
        if filtered_df is not None:
            filtered_ctrl_df, filtered_exp_df = make_control_experiment_df(df=filtered_df)
            if not filtered_ctrl_df.empty:
                filtered_ctrl_df.to_excel(writer, sheet_name="Filtered_Ctrl", index=False)
                saved_sheet.append("Filtered_Ctrl")
            if not filtered_exp_df.empty:
                filtered_exp_df.to_excel(writer, sheet_name="Filtered_Exp", index=False)
                saved_sheet.append("Filtered_Exp")
        # EdgeRemoved
        if edge_rem_df is not None:
            edgerem_ctrl_df, edgerem_exp_df = make_control_experiment_df(df=edge_rem_df)
            if not edgerem_ctrl_df.empty:
                edgerem_ctrl_df.to_excel(writer, sheet_name="Filtered&EdgeRem_Ctrl", index=False)
                saved_sheet.append("Filtered&EdgeRem_Ctrl")
            if not edgerem_exp_df.empty:
                edgerem_exp_df.to_excel(writer, sheet_name="Filtered&EdgeRem_Exp", index=False)
                saved_sheet.append("Filtered&EdgeRem_Exp")
        # three_face
        if three_face_dict is not None:
            pattern_codes = list(three_face_dict.keys())
            for code in pattern_codes:
                if not three_face_dict[code].empty:
                    three_face_ctrl_df, three_face_exp_df = make_control_experiment_df(df=three_face_dict[code])
                    if not three_face_ctrl_df.empty:
                        three_face_ctrl_df.to_excel(writer, sheet_name=f"Filtered&EdgeRem-{code}_Ctrl", index=False)
                        saved_sheet.append(f"Filtered&EdgeRem-{code}_Ctrl")
                    if not three_face_exp_df.empty:
                        three_face_exp_df.to_excel(writer, sheet_name=f"Filtered&EdgeRem-{code}_Exp", index=False)
                        saved_sheet.append(f"Filtered&EdgeRem-{code}_Exp")
        # removed by edge
        if removed_by_edge is not None:
            if not removed_by_edge.empty:
                removed_by_edge.to_excel(writer, sheet_name="Removed_by_EdgeRemoval", index=False)
                saved_sheet.append("Removed_by_EdgeRemoval")
        # removed by edge three_face
        if removed_by_three_face_dict is not None:
            pattern_codes = list(removed_by_three_face_dict.keys())
            for code in pattern_codes:
                if not removed_by_three_face_dict[code].empty:
                    removed_by_three_face_dict[code].to_excel(writer, sheet_name=f"Removed_by_EdgeRem-{code}", index=False)
                    saved_sheet.append(f"Removed_by_EdgeRem-{code}")
        # three face number summary
        if three_face_number_summary is not None:
            number_summary_ctrl_df, number_summary_exp_df = make_control_experiment_df(df=three_face_number_summary)
            if not number_summary_ctrl_df.empty:
                number_summary_ctrl_df.to_excel(writer, sheet_name="Number_Summary_Ctrl",index=False)
                saved_sheet.append("Number_Summary_Ctrl")
            if not number_summary_exp_df.empty:
                number_summary_exp_df.to_excel(writer,sheet_name="Number_Summary_Exp",index=False)
                saved_sheet.append("Number_Summary_Exp")
    logger.info(f"Saved Excel. sheet {saved_sheet}, path={str(output_excel_path)}")

def save_csv_and_excel(output_dir:Path,
                        csv_base_name:str,
                        excel_and_dir_base_name:str,
                        time_str:str,
                        raw_df:Optional[pd.DataFrame] = None,
                        filtered_df:Optional[pd.DataFrame] = None,
                        edge_rem_df:Optional[pd.DataFrame] = None,
                        removed_by_edge:Optional[pd.DataFrame] = None,
                        three_face_dict:Optional[Dict[str,pd.DataFrame]] = None,
                        removed_by_three_face_dict:Optional[Dict[str,pd.DataFrame]] = None,
                        three_face_number_summary:Optional[pd.DataFrame] = None,
                        ): 
    """Save CSV folders and Excel workbooks for the requested result datasets."""
    if _check_argument(dfs=[raw_df, filtered_df, edge_rem_df, removed_by_edge, three_face_number_summary], df_dicts=[three_face_dict, removed_by_three_face_dict]):
        return

    output_subdir:Path = output_dir/ f"{excel_and_dir_base_name}_csv_{time_str}"
    output_subdir.mkdir(exist_ok=True, parents=True)
    # save raw csv
    if (raw_df is not None) and (not raw_df.empty):
        save_control_experiment_csv(df=raw_df,output_subdir=output_subdir,base_name=f"{csv_base_name}_Raw_{time_str}")
    # save filtered csv
    if (filtered_df is not None) and (not filtered_df.empty):
        save_control_experiment_csv(df=filtered_df,output_subdir=output_subdir,base_name=f"{csv_base_name}_Filtered_{time_str}")
    # save filtered and edge removed csv
    if (edge_rem_df is not None) and (not edge_rem_df.empty):
        save_control_experiment_csv(df=edge_rem_df,output_subdir=output_subdir,base_name=f"{csv_base_name}_Filtered_and_Edge_Removed_{time_str}")
    
    # save three face removed csv
    if three_face_dict is not None:
        pattern_codes = list(three_face_dict.keys())
        for code in pattern_codes:
            if not three_face_dict[code].empty:
                save_control_experiment_csv(df=three_face_dict[code],output_subdir=output_subdir,base_name=f"{csv_base_name}_Filtered_and_Edge_Removed-{code}_{time_str}")
    
    # save three face number csv
    if (three_face_number_summary is not None) and (not three_face_number_summary.empty):
        save_control_experiment_csv(df=three_face_number_summary,output_subdir=output_subdir,base_name=f"{csv_base_name}_{time_str}")
    # save excel
    excel_name = f"{excel_and_dir_base_name}_{time_str}"
    save_control_experiment_excel(raw_df=raw_df,
                              filtered_df=filtered_df,
                              edge_rem_df=edge_rem_df,
                              output_dir=output_dir,
                              base_name=excel_name,
                              removed_by_edge=removed_by_edge,
                              three_face_dict=three_face_dict,
                              removed_by_three_face_dict=removed_by_three_face_dict,
                              three_face_number_summary=three_face_number_summary,
                              )

def save_csv_excel_per_mouse(
                        GroupAssignment:Dict,
                        output_dir:Path,
                        time_str:str,
                        unique_source_files:List[str],
                        raw_df:Optional[pd.DataFrame] = None,
                        filtered_df:Optional[pd.DataFrame] = None,
                        edge_rem_df:Optional[pd.DataFrame] = None,
                        three_face_dict:Optional[Dict[str,pd.DataFrame]] = None,
):  
    """Save per-mouse CSV and Excel outputs grouped by source file."""
    if _check_argument(dfs=[raw_df, filtered_df, edge_rem_df],df_dicts=[three_face_dict]):
        return
    
    mouse_id_to_source_file_dict = {}
    for source_file in unique_source_files:
        mouse_id = _sample_id_from_name(source_file)[0]
        if mouse_id not in mouse_id_to_source_file_dict.keys():
            mouse_id_to_source_file_dict[mouse_id] = []
        mouse_id_to_source_file_dict[mouse_id].append(source_file)

    if mouse_id_to_source_file_dict.keys() != GroupAssignment.keys():
        logger.error(f"The `mouse_id` values in the `GroupAssignment` and `Step2` CSV files do not match.{mouse_id_to_source_file_dict.keys()=}, {GroupAssignment.keys()=}")
    logger.info(f"Number of images per mouse_id: {[(mouse_id, len(source_files)) for mouse_id, source_files in mouse_id_to_source_file_dict.items()]}")

    dfs_per_mouse:Dict[str,pd.DataFrame] = {}
    per_mouse_order = []
    def _per_mouse_df_dict_and_order(df:pd.DataFrame,base_name:str):
        """Collect per-mouse DataFrames and preserve the sheet export order."""
        for mouse_id, source_files in mouse_id_to_source_file_dict.items():
            mouse_df = df[df["source_file"].isin(source_files)]
            sheet_name = f"{base_name}_{mouse_id}"
            dfs_per_mouse[sheet_name] = mouse_df
            per_mouse_order.append(sheet_name)

    if (raw_df is not None) and (not raw_df.empty):
        _per_mouse_df_dict_and_order(df=raw_df,base_name="Raw")
    if (filtered_df is not None) and (not filtered_df.empty):
        _per_mouse_df_dict_and_order(df=filtered_df,base_name="Filtered")
    if (edge_rem_df is not None) and (not edge_rem_df.empty):
        _per_mouse_df_dict_and_order(df=edge_rem_df,base_name="Filtered&EdgeRem")
    if (three_face_dict is not None):
        pattern_codes = list(three_face_dict.keys())
        for code in pattern_codes:
            if not three_face_dict[code].empty:
                three_face_df = three_face_dict[code]
                _per_mouse_df_dict_and_order(df=three_face_df,base_name=code)

    output_per_mouse = output_dir / "per_mouse"
    output_per_mouse.mkdir(exist_ok=True)
    for sheet_name in per_mouse_order:
        sub_df = dfs_per_mouse[sheet_name]
        sub_df.to_csv(output_per_mouse/f"{sheet_name}_{time_str}.csv",index=False)
        logger.info(f"Saved csv. per mouse. {sheet_name} rows={len(sub_df)} cols={len(sub_df.columns)}")
    per_mouse_excel_path = output_per_mouse/f"per_mouse_Data_{time_str}.xlsx"
    with pd.ExcelWriter(_to_windows_long_path(str(per_mouse_excel_path)), engine="openpyxl") as writer:
        for sheet_name in per_mouse_order:
            sub_df = dfs_per_mouse[sheet_name]
            sub_df.to_excel(writer, sheet_name=sheet_name, index=False)
    logger.info(f"Saved Excel. sheets={per_mouse_order} path={per_mouse_excel_path!s}")


# ==========
# Deduplicated Object Measurements
# ==========
def blank_duplicated_object_measurements(df:pd.DataFrame) -> pd.DataFrame:
    """Return a copy with repeated object measurements blanked per source image.

    Keep the first occurrence of each channel's object name within each image.
    For later occurrences, set that channel's measurement columns, including
    ``FromAIVIA_`` columns, to NaN. Rows, object names, and ratio columns remain.
    """
    del_dup_obj_df = df.copy()
    for ch in ["Ch1", "Ch2"]:
        ch_col_names = [
            col for col in del_dup_obj_df.columns
            if str(col).startswith(f"{ch} ") or str(col).startswith(f"FromAIVIA_{ch} ")
            ]
        if f'{ch} Object name' in ch_col_names:
            logger.info(f"Blanking repeated {ch} object measurements within each source image...")
            ch_dup_mask = del_dup_obj_df.duplicated(subset=['source_file', f'{ch} Object name'], keep='first')
            ch_col_names.remove(f'{ch} Object name')
            del_dup_obj_df.loc[ch_dup_mask, ch_col_names] = np.nan
            logger.info(f"Object measurements ({ch}): input_rows={len(ch_dup_mask)}, {ch_dup_mask.sum()} rows with repeated {ch} measurements blanked")
        else:
            raise ValueError(f"'{ch} Object name' columns is not found. Cannot deduplicate.")
    return del_dup_obj_df



###################
# RUN ANALYSIS
###################

# ==========
# Load Step2 csv (Raw)
# ==========
Step2_csv_path = Path(config["Step3"]["Step2_csv_path"])
logger.info(f"Step2_csv={str(Step2_csv_path)}")
df = pd.read_csv(_to_windows_long_path(Step2_csv_path))
logger.info(f"Step2_csv: rows={len(df)}, cols={len(df.columns)}, " 
            f"Control_Image={len(df[df['Genotype']=='Control']['source_file'].unique())}, "
            f"Experiment_Image={len(df[df['Genotype']=='Experiment']['source_file'].unique())}"
            )

# ==========
# filter threshold config
# ==========
ellipsoid_shortest_axis_threshold_um = config["Step3"]["ellipsoid_shortest_axis_threshold_um"]
min_distance = config["Step3"]["min_distance"]
max_distance = config["Step3"]["max_distance"]
logger.info(f"{ellipsoid_shortest_axis_threshold_um=}, {min_distance=}, {max_distance=}")

# ==========
# Filter
# ==========
filter_keep_mask_df = pd.DataFrame(index=df.index)
filter_keep_mask_df["All"] = True

filter_keep_mask_df["is_Intensity_keep_mask"] = keep_mask_intensity_outlier_rows(df=df)
filter_keep_mask_df["is_Ellipsoid_Shortest_keep_mask"] = keep_mask_rows_below_shortest_axis_threshold(df=df, threshold=ellipsoid_shortest_axis_threshold_um)
filter_keep_mask_df["is_Distance_range_keep_mask"] = keep_mask_rows_by_distance_range(df=df,min_distance_inclusive=min_distance,max_distance_inclusive=max_distance)

filter_keep_mask_df["All"] = filter_keep_mask_df.all(axis=1)
logger.info(f"Filter All: input_rows={len(df)} kept_rows={sum(filter_keep_mask_df['All'])} excluded_rows={sum(~filter_keep_mask_df['All'])}")

# ==========
# Edge Remove
# ==========
edge_bool =dict()
edge_bool["Ch1"] = pd.DataFrame(_edge_sides_series_for_channel(df=df,ch_prefix="Ch1",restrict_sides=None))
edge_bool["Ch2"] = pd.DataFrame(_edge_sides_series_for_channel(df=df,ch_prefix="Ch2",restrict_sides=None))

edge_keep_mask = ~(edge_bool["Ch1"].any(axis=1) | edge_bool["Ch2"].any(axis=1))
logger.info(f"Edge 6Face: input_rows={len(df)}, kept_rows={sum(edge_keep_mask)}, excluded_rows={sum(~edge_keep_mask)}")
edge_keep_mask_three_face = pd.DataFrame()
axes = {'X': ('XL', 'XU'), 'Y': ('YL', 'YU'), 'Z': ('ZL', 'ZU')}
for xs in axes['X']:
    for ys in axes['Y']:
        for zs in axes['Z']:
            bool_series = ~(edge_bool["Ch1"][[xs,ys,zs]].any(axis=1) | edge_bool["Ch2"][[xs,ys,zs]].any(axis=1))
            edge_keep_mask_three_face[f"{xs}-{ys}-{zs}"] = bool_series
            logger.info(f"Edge-{xs}-{ys}-{zs}: input_rows={len(df)}, kept_rows={sum(bool_series)}, excluded_rows={sum(~bool_series)}")


removed_by_edge = df[filter_keep_mask_df["All"] & ~edge_keep_mask].copy()
removed_by_edge.insert(0, "Exclusion Reason", "Edge")
removed_by_three_face = {}
for edge_col in edge_keep_mask_three_face.columns:
    mask = filter_keep_mask_df["All"] & ~edge_keep_mask_three_face[edge_col]
    removed_by_three_face[edge_col] = df[mask].copy()
    removed_by_three_face[edge_col].insert(0, "Exclusion Reason", f"Edge-{edge_col}")

# ==========
# n vs m (pre_post)
# ==========
source_file_order = sorted(df["source_file"].dropna().unique(), key=_file_sort_key)
n_m_label:Dict[str,pd.DataFrame] = dict()
n_m_count:Dict[str,pd.DataFrame] =  dict()


raw_df = df.copy()
logger.info(f"Start searching n_m synapse (Raw: rows={len(raw_df)})")
n_m_label_raw, n_m_count_raw = add_n_m_column_and_count(df=raw_df, source_file_order=source_file_order)
n_m_label["Raw"] = n_m_label_raw
n_m_count["Raw"] = n_m_count_raw

filtered_df = df[filter_keep_mask_df["All"]].copy()
logger.info(f"Start searching n_m synapse (Filtered: rows={len(filtered_df)})")
n_m_label_filtered, n_m_count_filtered = add_n_m_column_and_count(df=filtered_df,source_file_order=source_file_order)
n_m_label["Filtered"] = n_m_label_filtered
n_m_count["Filtered"] = n_m_count_filtered

keep_mask = filter_keep_mask_df["All"] & edge_keep_mask
edge_rem_df = df[keep_mask].copy()
logger.info(f"Start searching n_m synapse (Filtered&EdgeRem: rows={len(edge_rem_df)})")
n_m_label_edge_rem, n_m_count_edge_rem = add_n_m_column_and_count(df=edge_rem_df,source_file_order=source_file_order)
n_m_label["Filtered&EdgeRem"] = n_m_label_edge_rem
n_m_count["Filtered&EdgeRem"] = n_m_count_edge_rem

edge_three_face:Dict[str,pd.DataFrame] = dict()
edge_three_face_count :Dict[str,pd.DataFrame] = dict()
for edge_col in edge_keep_mask_three_face.columns:
    keep_mask = filter_keep_mask_df["All"] & edge_keep_mask_three_face[edge_col]
    edge_three_face[f"Filtered&EdgeRem-{edge_col}"] = df[keep_mask].copy()
    logger.info(f"Start searching n_m synapse (Filtered&EdgeRem-{edge_col}): rows={len(edge_three_face[f'Filtered&EdgeRem-{edge_col}'])}")
    n_m_label_three_face, n_m_count_three_face = add_n_m_column_and_count(df=edge_three_face[f"Filtered&EdgeRem-{edge_col}"],source_file_order=source_file_order)
    n_m_label[f"Filtered&EdgeRem-{edge_col}"] = n_m_label_three_face
    n_m_count[f"Filtered&EdgeRem-{edge_col}"] = n_m_count_three_face
    edge_three_face_count[f"Filtered&EdgeRem-{edge_col}"] = n_m_count_three_face

# ==========
# Deduplicated Object Measurements
# ==========
raw_df = pd.concat([raw_df,n_m_label["Raw"]],axis=1)
dedup_raw = blank_duplicated_object_measurements(df=raw_df)

filtered_df = pd.concat([filtered_df,n_m_label["Filtered"]],axis=1)
dedup_filtered = blank_duplicated_object_measurements(df=filtered_df)

edge_rem_df = pd.concat([edge_rem_df,n_m_label["Filtered&EdgeRem"]],axis=1)
dedup_edge_rem = blank_duplicated_object_measurements(df=edge_rem_df)

dedup_edge_three_face = dict()
for edge_col in edge_keep_mask_three_face.columns:
    edge_three_face[f"Filtered&EdgeRem-{edge_col}"] = pd.concat([edge_three_face[f"Filtered&EdgeRem-{edge_col}"],n_m_label[f"Filtered&EdgeRem-{edge_col}"]],axis=1)
    dedup = blank_duplicated_object_measurements(edge_three_face[f"Filtered&EdgeRem-{edge_col}"])
    dedup_edge_three_face[f"Filtered&EdgeRem-{edge_col}"] = dedup

# ==========
# Three Face Number Summary
# ==========
three_face_number_summary = pd.DataFrame()
three_face_number_summary["source_file"] = n_m_count["Raw"]["source_file"]
three_face_number_summary["Genotype"] = n_m_count["Raw"]["Genotype"]
# three_face_number_summary["Raw"] = n_m_count["Raw"]["n_synapse"]
# three_face_number_summary["Filtered"] = n_m_count["Filtered"]["n_synapse"]
# three_face_number_summary["Filtered&EdgeRem"] = n_m_count["Filtered&EdgeRem"]["n_synapse"]
pattern_codes = list(edge_three_face.keys())
for code in pattern_codes:
    three_face_number_summary[code] = n_m_count[code]["n_synapse"]
three_face_number_summary["Mean_3Face_EdgeRem"] = np.mean(three_face_number_summary[pattern_codes], axis=1)

# ==========
# Save
# ==========
"""save_csv_and_excel(output_dir=output_dir,
                   csv_base_name="Before_Dedup_Data",
                   excel_and_dir_base_name="Before_Dedup_Synapse_Analysis_Data",
                   time_str=time_str,
                   raw_df=raw_df,
                   filtered_df=filtered_df,
                   edge_rem_df=edge_rem_df,
                   #three_face_dict={str(key).removeprefix("Filtered&EdgeRem-"):value for key, value in edge_three_face.items() if key in pattern_codes},
                   #removed_by_edge=removed_by_edge,
                   #removed_by_three_face_dict=removed_by_three_face
                   )"""

save_csv_and_excel(output_dir=output_dir,
                    csv_base_name="Data",
                    excel_and_dir_base_name="Synapse_Analysis_Data",
                    time_str=time_str,
                    #raw_df=dedup_raw,
                    #filtered_df=dedup_filtered,
                    edge_rem_df=dedup_edge_rem, 
                    #three_face_dict={str(key).removeprefix("Filtered&EdgeRem-"):value for key, value in dedup_edge_three_face.items() if key in pattern_codes},
                    #removed_by_edge=removed_by_edge,
                    #removed_by_three_face_dict={str(key).removeprefix("Filtered&EdgeRem-"):value for key, value in removed_by_three_face.items() if key in pattern_codes}
                    )

save_csv_and_excel(output_dir=output_dir,
                   csv_base_name="Number",
                   excel_and_dir_base_name="Synapse_Number_per_Img",
                   time_str=time_str,
                   #raw_df=n_m_count["Raw"],
                   #filtered_df=n_m_count["Filtered"],
                   edge_rem_df=n_m_count["Filtered&EdgeRem"],
                   three_face_dict={str(key).removeprefix("Filtered&EdgeRem-"):value for key, value in n_m_count.items() if key in pattern_codes},
                   )

save_csv_and_excel(output_dir=output_dir,
                   csv_base_name="Number_Summary",
                   excel_and_dir_base_name="3Face_EdgeRem_Synapse_Number_per_Img",
                   time_str=time_str,
                   three_face_number_summary=three_face_number_summary
                   )



# ==========
# Split by n_m 
# ==========

all_labels = list(pd.concat([v["n vs m (pre_post)"] for v in n_m_label.values()],axis=0).unique())
n_m_split_folder = output_dir/f"Split_by_n_m_{time_str}"
n_m_split_folder.mkdir(exist_ok=True)
for label in all_labels:
    logger.info(f"Start to save 'Split_by_{label}'.")
    save_csv_and_excel(output_dir=n_m_split_folder,
                csv_base_name=f"split_by_{label}",
                excel_and_dir_base_name=str(label),
                time_str=time_str,
                #raw_df=dedup_raw[dedup_raw["n vs m (pre_post)"] == label], 
                #filtered_df=dedup_filtered[dedup_filtered["n vs m (pre_post)"] == label],
                edge_rem_df=dedup_edge_rem[dedup_edge_rem["n vs m (pre_post)"] == label],
                #three_face_dict={str(key).removeprefix("Filtered&EdgeRem-"): value[value["n vs m (pre_post)"] == label] for key, value in dedup_edge_three_face.items() if key in pattern_codes}
                )
        

# ==========
# Save per mouse
# ==========
GroupAssignment = config["General"]["GroupAssignment"]
save_csv_excel_per_mouse(GroupAssignment=GroupAssignment,
                         output_dir=output_dir,
                         time_str=time_str,
                         unique_source_files=list(df["source_file"].unique()),
                         # raw_df=dedup_raw,
                         # filtered_df=dedup_filtered,
                         edge_rem_df=dedup_edge_rem,
                         # three_face_dict=dedup_edge_three_face
                         )

# ==========
# Excluded Reason
# ==========
audit_df = df.copy()
audit_df["Failed Intensity"] = ~filter_keep_mask_df["is_Intensity_keep_mask"]
audit_df["Failed Axis"] = ~filter_keep_mask_df["is_Ellipsoid_Shortest_keep_mask"]
audit_df["Failed Distance"] = ~filter_keep_mask_df["is_Distance_range_keep_mask"]
audit_df["Failed Edge"] = ~edge_keep_mask
for edge_col in edge_keep_mask_three_face.columns:
    audit_df[f"Failed Edge-{edge_col}"] = ~edge_keep_mask_three_face[edge_col]

audit_df = pd.concat([audit_df,edge_bool["Ch1"].add_prefix("Ch1_"),edge_bool["Ch2"].add_prefix("Ch2_")],axis=1)

audit_df["Is Valid"] = ~(
    audit_df["Failed Intensity"]
    | audit_df["Failed Axis"]
    | audit_df["Failed Distance"]
    | audit_df["Failed Edge"]
)

def reasons(row):
    """Build a readable exclusion-reason string for an audit row."""
    r = []
    if row["Failed Intensity"]:
        r.append("Intensity")
    if row["Failed Axis"]:
        r.append("Ellipsoid Shortest Axis")
    if row["Failed Distance"]:
        r.append("Distance")
    if row["Failed Edge"]:
        r.append("Edge")
    return "; ".join(r)

audit_df["Exclusion Reason"] = audit_df.apply(reasons, axis=1)
# audit_df.to_csv(output_dir/f"excluded_reasons_{time_str}.csv")

logger.info("All processing is complete!")
alert_warning()
# %%
