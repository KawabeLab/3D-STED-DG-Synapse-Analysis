# %%
# Step 1: Detect close Ch1(pre)/Ch2(post) synapse candidates
"""
Overview:
Step1 reads paired Ch1(pre) and Ch2(post) measurement Excel files exported from AIVIA or
a compatible workflow. It extracts object coordinates from Center of Mass
X/Y/Z sheets, identifies Ch1(pre)/Ch2(post) object pairs within the user-defined maximum
distance, and writes a matched synapse-candidate table containing object
names, coordinates, distance values, and available measurement data.

Output:
- Excel files containing matched close-object pairs for each Ch1(pre)/Ch2(post) file
  pair.
- Optional run log file.

Dependencies:
- pandas, numpy, logging.
"""
# ==========
# Import
# ==========
import os
import pathlib
import numpy as np
import pandas as pd
import datetime
import logging
import yaml
from typing import Dict

from utils import _to_windows_long_path, _sanitize_path_text, _file_sort_key, setup_logging, alert_warning

# ==========
# Log
# ==========
logger = logging.getLogger(__name__)

# ==========
# Excel Background Color
# ==========
XYZ_COLOR = "#E4ECF4"
CH1_COLOR = "#EBF1DE"
CH2_COLOR = "#FDE9D9"
DISTANCE_COLOR = "#F2DCDB"


###################
# DEFINE FUNCTION
###################
def validate_object_names(xlsx:Dict[str,pd.DataFrame], object_names:pd.Series):
    """Validate that all measurement sheets share the same object names."""
    xlsx_copy = xlsx.copy()
    object_names_copy = object_names.copy()
    for sheet_name, sheet_df in xlsx_copy.items():
        if "Summary" not in sheet_name and "Cross Sections" not in sheet_name:
            if not sheet_df.iloc[:, 0].equals(object_names_copy):
                raise ValueError
    object_names_set = set(object_names_copy)
    if len(object_names_set) != len(object_names_copy):
        raise ValueError

def extract_data(xlsx: dict):
    """Extract and normalize the required data from an Excel file."""
    data = {}
    for sheet_name, sheet_df in xlsx.items():
        if "Summary" not in sheet_name and "Cross Sections" not in sheet_name:
            full_title = sheet_df.columns[0]
            values = sheet_df.iloc[:, 1].to_numpy()
            if full_title in data:
                raise ValueError(f"Duplicate measurement name: {full_title}")
            data[full_title] = values

    xyz_sheet_name = {}
    x_exists, y_exists, z_exists = False, False, False
    for full_title in data.keys():
        if "Center of Mass X" in full_title:
            if x_exists: raise ValueError("ERROR: Multiple x-coordinate sheets were detected in the Excel file.")
            x_exists = True
            xyz_sheet_name["x"] = full_title
        elif "Center of Mass Y" in full_title:
            if y_exists: raise ValueError("ERROR: Multiple y-coordinate sheets were detected in the Excel file.")
            y_exists = True
            xyz_sheet_name["y"] = full_title
        elif "Center of Mass Z" in full_title:
            if z_exists: raise ValueError("ERROR: Multiple z-coordinate sheets were detected in the Excel file.")
            z_exists = True
            xyz_sheet_name["z"] = full_title

    if not (x_exists and y_exists and z_exists):
        raise ValueError("ERROR: No XYZ coordinate sheets were found in the Excel file.")

    x = data.pop(xyz_sheet_name["x"])
    y = data.pop(xyz_sheet_name["y"])
    z = data.pop(xyz_sheet_name["z"])

    x = pd.to_numeric(x, errors="raise")
    y = pd.to_numeric(y, errors="raise")
    z = pd.to_numeric(z, errors="raise")

    x_sheet_df = xlsx[xyz_sheet_name["x"]]
    object_names = x_sheet_df.iloc[:, 0]
    validate_object_names(xlsx=xlsx,object_names=object_names)
    xyz_array = np.array([x, y, z]).transpose()
    xyz_data = {"sheet_name": xyz_sheet_name, "array": xyz_array}
    return xyz_data, data, object_names

def select_close_objects(ch1_xlsx_path: str, ch2_xlsx_path: str, max_distance: float, xyz_color: str, ch1_color: str, ch2_color: str, distance_color):
    """Select object pairs whose distance is within the maximum threshold."""
    ch1_xlsx = pd.read_excel(io=_to_windows_long_path(str(ch1_xlsx_path)), sheet_name=None)
    ch2_xlsx = pd.read_excel(io=_to_windows_long_path(str(ch2_xlsx_path)), sheet_name=None)

    ch1_coords_data, ch1_other_data, ch1_obj_names = extract_data(ch1_xlsx)
    ch2_coords_data, ch2_other_data, ch2_obj_names = extract_data(ch2_xlsx)

    selected_data = {}

    selected_data["Ch1 Object name"] = []
    selected_data["Ch1 " + ch1_coords_data["sheet_name"]["x"]] = []
    selected_data["Ch1 " + ch1_coords_data["sheet_name"]["y"]] = []
    selected_data["Ch1 " + ch1_coords_data["sheet_name"]["z"]] = []
    for sheet_name in ch1_other_data:
        selected_data["Ch1 " + sheet_name] = []

    selected_data["Ch2 Object name"] = []
    selected_data["Ch2 " + ch2_coords_data["sheet_name"]["x"]] = []
    selected_data["Ch2 " + ch2_coords_data["sheet_name"]["y"]] = []
    selected_data["Ch2 " + ch2_coords_data["sheet_name"]["z"]] = []
    for sheet_name in ch2_other_data:
        selected_data["Ch2 " + sheet_name] = []

    selected_data["Distance"] = []

    ch1_xyz_all = ch1_coords_data["array"]
    ch2_xyz_all = ch2_coords_data["array"]

    for ch1_idx, ch1_xyz in enumerate(ch1_xyz_all):
        disp_xyz = ch2_xyz_all - ch1_xyz
        distance = np.linalg.norm(disp_xyz, axis=1)
        ch2_indexes = np.argwhere(distance <= max_distance).flatten()

        for ch2_idx in ch2_indexes:
            selected_data["Ch1 Object name"].append(ch1_obj_names.iloc[ch1_idx])
            selected_data["Ch1 " + ch1_coords_data["sheet_name"]["x"]].append(ch1_xyz[0])
            selected_data["Ch1 " + ch1_coords_data["sheet_name"]["y"]].append(ch1_xyz[1])
            selected_data["Ch1 " + ch1_coords_data["sheet_name"]["z"]].append(ch1_xyz[2])
            for sheet_name, values in ch1_other_data.items():
                if ch1_idx < len(values):
                    selected_data["Ch1 " + sheet_name].append(values[ch1_idx])
                else:
                    logger.warning(f"[WARNING] '{ch1_xlsx_path}' {sheet_name}  row count does not match; missing values will be filled with NaN.")
                    selected_data["Ch1 " + sheet_name].append(np.nan)

            ch2_xyz = ch2_xyz_all[ch2_idx]
            selected_data["Ch2 Object name"].append(ch2_obj_names.iloc[ch2_idx])
            selected_data["Ch2 " + ch2_coords_data["sheet_name"]["x"]].append(ch2_xyz[0])
            selected_data["Ch2 " + ch2_coords_data["sheet_name"]["y"]].append(ch2_xyz[1])
            selected_data["Ch2 " + ch2_coords_data["sheet_name"]["z"]].append(ch2_xyz[2])
            for sheet_name, values in ch2_other_data.items():
                if ch2_idx < len(values):
                    selected_data["Ch2 " + sheet_name].append(values[ch2_idx])
                else:
                    logger.warning(f"[WARNING] '{ch2_xlsx_path}' {sheet_name}  row count does not match; missing values will be filled with NaN.")
                    selected_data["Ch2 " + sheet_name].append(np.nan)

            selected_data["Distance"].append(distance[ch2_idx])

    df = pd.DataFrame(selected_data)
    if len(df) == 0:
        logger.warning(f"[WARNING] Not found Ch1 Object & Ch2 Object pair in {ch1_xlsx_path,ch2_xlsx_path} ({max_distance=})")

    if df.isnull().any().any():
        logger.warning(f"[WARNING] {ch1_xlsx_path,ch2_xlsx_path} contains NaN values. Processing will continue.")

    xyz_column = list(map(lambda x: "Ch1 " + x, ch1_coords_data["sheet_name"].values())) + list(map(lambda x: "Ch2 " + x, ch2_coords_data["sheet_name"].values()))
    ch1_column = ["Ch1 Object name"] + list(map(lambda x: "Ch1 " + x, ch1_other_data))
    ch2_column = ["Ch2 Object name"] + list(map(lambda x: "Ch2 " + x, ch2_other_data))
    distance_column = ["Distance"]

    styler = df.style \
        .set_properties(subset=xyz_column, **{"background-color": XYZ_COLOR}) \
        .set_properties(subset=ch1_column, **{"background-color": CH1_COLOR}) \
        .set_properties(subset=ch2_column, **{"background-color": CH2_COLOR}) \
        .set_properties(subset=distance_column, **{"background-color": DISTANCE_COLOR})
    return styler

def find_and_validate_file_pairs(ch1_root: pathlib.Path, ch2_root: pathlib.Path):
    """Find valid Ch1(pre) and Ch2(post) file pairs and report inconsistencies."""
    def get_file_map(root_path):
        """Build a mapping from sample keys to Excel files."""
        file_map = {}
        for xlsx in root_path.glob("[Jj][Oo][Bb] */Measurements/*_PrintToExcel.xlsx"):
            parts = xlsx.name.split('_')
            head = '_'.join(parts[0:2])
            file_map.setdefault(head, []).append(xlsx)
        return file_map

    logger.info("--- File check start ---")
    ch1_map = get_file_map(ch1_root)
    ch2_map = get_file_map(ch2_root)

    ch1_unique_heads = set()
    logger.info(">> Checking the Ch1(pre) folder...")
    for head, paths in ch1_map.items():
        if len(paths) > 1:
            logger.warning(f"  [WARNING] Duplicate file name in Ch1. This file will be skipped: {head}")
            for p in paths:
                logger.warning(f"    - {p.resolve()}")
        else:
            ch1_unique_heads.add(head)

    ch2_unique_heads = set()
    logger.info("\n>> Checking the Ch2(post) folder...")
    for head, paths in ch2_map.items():
        if len(paths) > 1:
            logger.warning(f"  [WARNING] Duplicate file name in Ch2. This file will be skipped: {head}")
            for p in paths:
                logger.warning(f"    - {p.resolve()}")
        else:
            ch2_unique_heads.add(head)

    logger.info("\n>> Checking Ch1(pre)/Ch2(post) pairs...")
    missing_in_ch2 = ch1_unique_heads - ch2_unique_heads
    for head in missing_in_ch2:
        ch1_filename = ch1_map[head][0].name
        logger.warning(f"  [WARNING] Skipping because no Ch2(post) pair was found: {ch1_filename}")

    missing_in_ch1 = ch2_unique_heads - ch1_unique_heads
    for head in missing_in_ch1:
        ch2_filename = ch2_map[head][0].name
        logger.warning(f"  [WARNING] Skipping because no Ch1(pre) pair was found: {ch2_filename}")

    valid_pairs = sorted(list(ch1_unique_heads.intersection(ch2_unique_heads)), key=_file_sort_key)

    logger.info("\n--- File check complete ---")
    if not valid_pairs:
        logger.info("No valid processable file pairs were found.")
        return None, None, None

    logger.info(f"Valid file pairs found: {len(valid_pairs)} were found.")
    return valid_pairs, ch1_map, ch2_map

###################
# RUN ANALYSIS
###################

def main():
    """Run Step1 synapse detection from configuration and save the outputs."""
    logger.info("Starting processing...")
    # ==========
    # Load Config
    # ==========
    with open("config.yaml",mode="r", encoding="utf-8") as f:
        config = yaml.safe_load(f)


    ch1_root_path = _sanitize_path_text(config["Step1"]["Ch1(pre)_Aivia_result_folder_path"])
    ch2_root_path = _sanitize_path_text(config["Step1"]["Ch2(post)_Aivia_result_folder_path"])
    output_path = _sanitize_path_text(config["General"]["outputs_root"])
    max_distance = config["Step1"]["Maximum_object_distance"]

    if not all([ch1_root_path, ch2_root_path, output_path, max_distance > 0]):
        logger.error("ERROR: Enter all fields correctly. The maximum distance must be greater than 0.")
        return

    try:
        ch1_root = pathlib.Path(ch1_root_path)
        ch2_root = pathlib.Path(ch2_root_path)
        output_root = pathlib.Path(output_path)
        os.makedirs(_to_windows_long_path(str(output_root)), exist_ok=True)
    except Exception as e:
        logger.error(f"ERROR: Invalid path. {e}")
        return
    
    # ==========
    # Log
    # ==========
    time_dt = datetime.datetime.now()
    time_str = time_dt.strftime("%Y%m%d-%H%M%S")
    TH = str(max_distance).replace(".","p")
    folder_name = f"Step1_synapse_detection_distance_TH_{TH}_{time_str}"
    subdir = output_root.joinpath(folder_name)
    os.makedirs(_to_windows_long_path(str(subdir)))

    setup_logging(log_file=_to_windows_long_path(subdir/f"Synapse_analysis_Step1_log_{time_str}.log"))
    logger.debug(f"{config['Step1']=}")
    logger.debug(f"{config['General']=}")

    # ==========
    # Find File Pair
    # ==========
    valid_heads, ch1_map, ch2_map = find_and_validate_file_pairs(ch1_root, ch2_root)

    # ==========
    # Select Close Objects
    # ==========
    logger.info("\n--- File-pair processing start ---")
    for head in valid_heads:
        ch1_xlsx = ch1_map[head][0]
        ch2_xlsx = ch2_map[head][0]
        try:
            logger.info(f"Processing: {head}")
            styler = select_close_objects(
                ch1_xlsx.resolve(),
                ch2_xlsx.resolve(),
                max_distance,
                xyz_color=XYZ_COLOR,
                ch1_color=CH1_COLOR,
                ch2_color=CH2_COLOR,
                distance_color=DISTANCE_COLOR
            )
            # ==========
            # Save
            # ==========
            result_filepath = subdir.joinpath(head + ".xlsx")
            styler.to_excel(_to_windows_long_path(str(result_filepath)), index=False)

            supplement_filepath = subdir.joinpath(head + "_supplemental_info.txt")
            with open(_to_windows_long_path(str(supplement_filepath)), "w", encoding="utf-8") as f:
                lines = [
                    "Result file path", str(result_filepath), "",
                    "Source Ch1(pre) file path", str(ch1_xlsx.resolve()), "",
                    "Source Ch2(post) file path", str(ch2_xlsx.resolve()), "",
                    "Created at", time_dt.strftime("%Y-%m-%dT%H:%M:%S"), "",
                    "Setting: Ch1(pre) workflow processor result folder", ch1_root_path, "",
                    "Setting: Ch2(post) workflow processor result folder", ch2_root_path, "",
                    "Setting: output folder for this program", output_path, "",
                    "Setting: maximum object-to-object distance", str(max_distance)
                ]
                f.write("\n".join(lines))

        except Exception as e:
            logger.error(f"  [ERROR] An error occurred while processing the following file pair. Skipping.")
            logger.error(f"    Ch1(pre) file: {ch1_xlsx.name}")
            logger.error(f"    Ch2(post) file: {ch2_xlsx.name}")
            logger.error(f"    Details: {e}")

    logger.info("\n--------------------------------------------------------------------")
    logger.info("All processing is complete！")
    logger.info(f"Results are saved in the following folder: {str(subdir.resolve())}")

    # ==========
    # update config
    # ==========
    config["Step2"]["Step1_folder_path"] = str(subdir.resolve())
    with open(_to_windows_long_path("config.yaml"),mode="w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)
    alert_warning()


if __name__ == "__main__":
    main()
# %%
