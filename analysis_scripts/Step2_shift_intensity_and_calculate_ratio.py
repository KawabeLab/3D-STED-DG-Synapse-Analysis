# %%
# ==========
# import
# ==========
from pathlib import Path
import re
import logging
import datetime
from typing import Dict, List
import yaml

import numpy as np
import pandas as pd

from utils import _to_windows_long_path, _sanitize_path_text, _file_sort_key, sort_columns_order, setup_logging, _sample_id_from_name, alert_warning

# ==========
# Load config
# ==========
with open(_to_windows_long_path("config.yaml"),mode="r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# ==========
# log
# ==========
logger = logging.getLogger(__name__)
time_dt = datetime.datetime.now()
time_str = time_dt.strftime("%Y%m%d-%H%M%S")
outputs_root = Path(_sanitize_path_text(config["General"]["outputs_root"]))
output_dir = outputs_root / f"Step2_preprocessing_{time_str}"
output_dir.mkdir(exist_ok=True,parents=True)
setup_logging(log_file=_to_windows_long_path(output_dir/f"Step2_{time_str}.log"))



################
# DEFINE FUNCTION
################

# ==========
# intensity - 32768
# ==========
def is_minus_32768_target_intensity_col_name(col_name: str) -> bool:
    """Return whether a column name represents an intensity measurement."""
    if ("Ratio (Ch2/Ch1) - " in col_name):
        return False
    if ("Want" in col_name):
        return False
    if ("Intensity" in col_name):
        if ("Min" in col_name) or ("Max" in col_name) or ("Mean" in col_name):
            return True
    return False

def shift_intensity_minus_32768(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract 32768 from intensity columns in place."""
    if df is None or df.empty:
        return df
    result_df = df.copy()
    target_cols = []
    for c in df.columns:
        sc = str(c)
        if is_minus_32768_target_intensity_col_name(col_name=sc):
            target_cols.append(c)

    if not target_cols:
        logger.info("shift_intensity_minus_32768: no target columns for subtracting 32768 from Intensity columns → skipped")
        return result_df

    for c in target_cols:
        result_df[f"FromAIVIA_{c}"] = df[c].copy()
        s = pd.to_numeric(df[c], errors='coerce')
        s2 = s - 32768
        s2 = s2.clip(lower=0)
        result_df[c] = s2

    logger.info(f"shift_intensity_minus_32768: subtracted 32768 from Intensity columns and set negative values to 0 (columns: {', '.join([str(c) for c in target_cols])})")
    return result_df


# ==========
# Ratio
# ==========
def _normalize_internal_channel_tokens(name: str) -> str:
    """Normalize internal channel tokens for matching channel-specific labels."""
    if not isinstance(name, str):
        name = str(name)

    normalized = name

    normalized = re.sub(
        r'(?<!\w)Want\s*\(2\)(?!\w)',
        'Want',
        normalized,
        flags=re.IGNORECASE,
    )

    normalized = re.sub(
        r'\bCh\d+\b',
        'Ch*',
        normalized,
        flags=re.IGNORECASE,
    )

    return normalized


def _compose_ratio_label(base_ch1: str, base_ch2: str) -> str:
    """Compose a ratio label from matched Ch1 and Ch2 labels."""
    if not isinstance(base_ch1, str):
        base_ch1 = str(base_ch1)
    if not isinstance(base_ch2, str):
        base_ch2 = str(base_ch2)

    label = base_ch1

    want_pattern = re.compile(
        r'(?<!\w)Want(?:\s*\(2\))?(?!\w)',
        flags=re.IGNORECASE,
    )
    want_matches_ch1 = list(want_pattern.finditer(base_ch1))
    want_matches_ch2 = list(want_pattern.finditer(base_ch2))

    if want_matches_ch1 and want_matches_ch2:
        m1 = want_matches_ch1[-1]
        m2 = want_matches_ch2[-1]

        token1 = m1.group(0)
        token2 = m2.group(0)

        left1 = _normalize_internal_channel_tokens(base_ch1[:m1.start()])
        right1 = _normalize_internal_channel_tokens(base_ch1[m1.end():])
        left2 = _normalize_internal_channel_tokens(base_ch2[:m2.start()])
        right2 = _normalize_internal_channel_tokens(base_ch2[m2.end():])

        if left1 == left2 and right1 == right2 and token1.casefold() != token2.casefold():
            label = f"{label[:m1.start()]}{token2} / {token1}{label[m1.end():]}"

    ch_pattern = re.compile(r'Ch(\d+)', flags=re.IGNORECASE)

    m1_base = None
    m2_base = None
    m1_label = None

    for m in ch_pattern.finditer(base_ch1):
        m1_base = m
    for m in ch_pattern.finditer(base_ch2):
        m2_base = m
    for m in ch_pattern.finditer(label):
        m1_label = m

    if (m1_base is not None) and (m2_base is not None) and (m1_label is not None):
        left1 = _normalize_internal_channel_tokens(base_ch1[:m1_base.start()])
        right1 = _normalize_internal_channel_tokens(base_ch1[m1_base.end():])
        left2 = _normalize_internal_channel_tokens(base_ch2[:m2_base.start()])
        right2 = _normalize_internal_channel_tokens(base_ch2[m2_base.end():])

        ch1_num = m1_base.group(1)
        ch2_num = m2_base.group(1)

        if left1 == left2 and right1 == right2 and ch1_num != ch2_num:
            label = (
                f"{label[:m1_label.start()]}"
                f"Ch{ch2_num} / Ch{ch1_num}"
                f"{label[m1_label.end():]}"
            )

    return label


def calculate_ratio(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Calculate ratio columns from matched Ch1 and Ch2 measurements."""
    ch1_map: Dict[str, str] = {}
    ch2_map: Dict[str, str] = {}
    label_map: Dict[str, str] = {}
    ch1_base_map: Dict[str, str] = {}
    ch2_base_map: Dict[str, str] = {}

    for col in df.columns:
        if col.startswith("Ch1 ") and "Object name" not in col:
            base = col.replace("Ch1 ", "", 1)
            key = _normalize_internal_channel_tokens(base)

            if key in ch1_map and ch1_map[key] != col:
                raise ValueError(
                    "Normalized key collision on Ch1 side: key=%r, keeping=%r, ignoring=%r",
                    key, ch1_map[key], col,
                )

            ch1_map[key] = col
            ch1_base_map[key] = base

    for col in df.columns:
        if col.startswith("Ch2 ") and "Object name" not in col:
            base = col.replace("Ch2 ", "", 1)
            key = _normalize_internal_channel_tokens(base)

            if key in ch2_map and ch2_map[key] != col:
                raise ValueError(
                    "Normalized key collision on Ch2 side: key=%r, keeping=%r, ignoring=%r",
                    key, ch2_map[key], col,
                )

            ch2_map[key] = col
            ch2_base_map[key] = base

    common_keys = set(ch1_map.keys()).intersection(ch2_map.keys())

    only_ch1 = set(ch1_map.keys()) - common_keys
    only_ch2 = set(ch2_map.keys()) - common_keys
    if only_ch1:
        logger.warning(f"Found only ch1 columns: {sorted(only_ch1)}")
    if only_ch2:
        logger.warning(f"Found only ch2 columns: {sorted(only_ch2)}")

    for k in common_keys:
        b1 = ch1_base_map.get(k, "")
        b2 = ch2_base_map.get(k, b1)
        label_map[k] = _compose_ratio_label(b1, b2)

    ordered_keys = sorted(common_keys, key=lambda k: str(label_map.get(k, k)).lower())

    ratio_cols_dict: Dict[str, pd.Series] = {}
    logger.info(f"Start: calculate Ratio; {ordered_keys}")

    for key in ordered_keys:
        ch1_col_name = ch1_map[key]
        ch2_col_name = ch2_map[key]
        param_label = label_map.get(key, key)

        with np.errstate(divide="ignore", invalid="ignore"):
            ch2_1_ratios = np.divide(df[ch2_col_name], df[ch1_col_name])

        assert isinstance(ch2_1_ratios, pd.Series), f"{type(ch2_1_ratios)}"

        colname = f"Ratio (Ch2/Ch1) - {param_label}"
        logger.debug(f"Calculated Ratio: {colname} = {ch2_col_name} / {ch1_col_name}")
        n_inf = int(np.isinf(ch2_1_ratios).sum())
        n_nan = int(pd.isna(ch2_1_ratios).sum())
        if n_inf or n_nan:
            logger.warning(
                "Ratio contains non-finite values: col=%s, inf=%d, nan=%d",
                colname,
                n_inf,
                n_nan,
            )
        if colname in ratio_cols_dict:
            raise ValueError(
                f"Ratio output label collision: {colname}. "
                f"Current key={key}, Ch1={ch1_col_name}, Ch2={ch2_col_name}"
            )
        ratio_cols_dict[colname] = ch2_1_ratios

    return ratio_cols_dict

def validate_step1_schemas(dfs: List[pd.DataFrame]) -> None:
    """Validate that all loaded Step1 DataFrames have matching columns."""
    if not dfs:
        raise FileNotFoundError("No Step1 Excel files were loaded.")

    base_df = dfs[0]
    base_cols = list(base_df.columns)

    for df in dfs[1:]:
        cols = list(df.columns)
        if cols != base_cols:
            missing = [c for c in base_cols if c not in cols]
            extra = [c for c in cols if c not in base_cols]
            raise ValueError(
                "Unexpected Step1 column schema.\n"
                f"Base file: {base_df['source_file'].unique()}\n"
                f"Problem file: {df['source_file'].unique()}\n"
                f"Missing columns: {missing}\n"
                f"Extra columns: {extra}"
            )



################
# RUN ANALYSIS
################

# ==========
# GroupAssignment
# ==========
step1_folder = Path(_sanitize_path_text(config["Step2"]["Step1_folder_path"]))
logger.info(f"Step1_folder={str(step1_folder)}")
step1_synapse_excel_list = sorted(list(step1_folder.glob("*.xlsx")),key=_file_sort_key)
logger.info(f"Step1 excel: {len(step1_synapse_excel_list)} files")

mouse_genotype = config["General"]["GroupAssignment"]
logger.debug(mouse_genotype)

# ==========
# Load Step1 Excel
# ==========
df_list = []
count_image_per_mouse = dict()
count_image_per_genotype = {"Control": [], "Experiment": []}
for path in step1_synapse_excel_list:
    mouse_id = _sample_id_from_name(path.name)[0]

    if mouse_id not in count_image_per_mouse.keys():
        count_image_per_mouse[mouse_id] = []
    count_image_per_mouse[mouse_id].append(path)

    genotype = mouse_genotype.get(mouse_id)

    if genotype not in {"Control", "Experiment"}:
        raise ValueError(
            f"Invalid or missing genotype assignment: mouse_id={mouse_id}, genotype={genotype}"
        )
    
    count_image_per_genotype[genotype].append(path)
    
    step1_df = pd.read_excel(_to_windows_long_path(path))
    step1_df["source_file"] = path.name
    step1_df["Genotype"] = genotype
    if len(step1_df) == 0:
        logger.warning(f"{path} doesn't have any data. This file will skip.")
    df_list.append(step1_df)

validate_step1_schemas(dfs=df_list)
if count_image_per_mouse.keys() != mouse_genotype.keys():
    missing = mouse_genotype.keys() - count_image_per_mouse.keys()
    logger.error(f"{missing} is in 'config.yaml / GroupAssignment', but I cannot find it in Step1 excel paths.")
logger.info(f"Number of images per mouse_id: {[(mouse_id, len(paths)) for mouse_id, paths in count_image_per_mouse.items()]}")
logger.info(f"Number of images per Genotype: {[(genotype, len(paths)) for genotype, paths in count_image_per_genotype.items()]}")
raw_df = pd.concat(df_list,axis=0,ignore_index=True)
assert isinstance(raw_df, pd.DataFrame)
raw_df = sort_columns_order(raw_df)
raw_df = raw_df.reset_index(drop=True)
df = raw_df.copy()


# ==========
# intensity - 32768
# ==========
df = shift_intensity_minus_32768(df=df)

# ==========
# Ratio
# ==========
ratio_col:Dict[str,pd.Series] = calculate_ratio(df=df)
ratio_df = pd.DataFrame(ratio_col)

ratio_col_order = sorted(list(ratio_col.keys()),key=lambda k: k.lower())
for colname in ratio_col_order:
    df[colname] = ratio_df[colname]

# ==========
# save csv
# ==========
Step2_csv_path = output_dir/f"Step2_preprocessing_{time_str}.csv"
df.to_csv(_to_windows_long_path(Step2_csv_path),index=False)
logger.info(f"Saved! Step2_csv_path = {str(Step2_csv_path)}")

# ==========
# update config
# ==========
config["Step3"]["Step2_csv_path"] = str(Step2_csv_path)
with open(_to_windows_long_path("config.yaml"),mode="w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)

logger.info("All processing is complete!")
alert_warning()

# %%
