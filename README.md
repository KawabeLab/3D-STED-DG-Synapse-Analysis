# README

## Overview

The Python code in this repository was used for the quantitative analysis of pre- and postsynaptic protein clusters in the following study:

- Article title: **Large-scale synaptic phenotyping at the mesoscale using 3D-STED microscopy in an ASD mouse model**
- DOI: [DOI]

The code consists of three scripts for synapse identification, classification, and quantitative analysis using measurement data for 3D objects exported from AIVIA.

If you use the code or data in this repository (including modified versions) in your research, we kindly ask you to cite the article listed above.

## Environment

The analysis reported in the article was performed in the following environment:

- OS: Windows 11
- Python: version 3.13
- pandas: version 2.2.3
- NumPy: version 2.2.5

PyYAML, openpyxl, and Jinja2 are also required to run the scripts.

## Instructions

Run the scripts in the following order: Step1, Step2, and Step3. The scripts contain cell delimiters (`# %%`) and can also be run interactively with Jupyter in Visual Studio Code or other development environments that support this feature.

In the `analysis_scripts` folder containing the scripts and `utils.py`, copy `config_sample.yaml` and save the copy as `config.yaml`. Use this folder as the working directory when running each script.

### Step1: Selection of close object pairs

Script: `Step1_select_close_objects_3D.py`

This script reads measurement data exported from AIVIA for the presynaptic (Ch1, Bassoon) and postsynaptic (Ch2, Homer1) markers and selects object pairs with center-to-center distances within the specified threshold.

The AIVIA output data used in this study are available in the `Ch1_Bassoon_Pre` and `Ch2_Homer1_Post` subfolders of `input_data`.

Set the parameters in `config.yaml` as follows:

```yaml
General:
  # Group assignment for each mouse
  # Control: WT, Experiment: Nlgn3 KO
  GroupAssignment:
    '10': Experiment
    '13': Experiment
    '14': Control
    '2': Control
    '3': Experiment
    '4': Control
    '5': Control
    '6': Experiment
    '7': Experiment
    '9': Control

  # Image dimensions and voxel size along each axis
  ImageInfo:
    image_pixels:
      x: 133
      y: 44
      z: 133
    pixel_size_um_per_px:
      x: 0.045
      y: 0.045
      z: 0.045

  # Path to the output folder
  outputs_root: '[Output folder path]'

Step1:
  # Paths to the folders containing the AIVIA output data
  Ch1(pre)_Aivia_result_folder_path: '../input_data/Ch1_Bassoon_Pre'
  Ch2(post)_Aivia_result_folder_path: '../input_data/Ch2_Homer1_Post'

  # Maximum distance between objects (µm)
  Maximum_object_distance: 0.25

Step2:
  # Automatically set when Step1 is run
  Step1_folder_path:

Step3:
  # Automatically set when Step2 is run
  Step2_csv_path:

  # Threshold for exclusion of objects at image edges (voxels)
  edge_threshold_px: 1

  # Threshold for Ellipsoid Shortest Axis Length (µm)
  ellipsoid_shortest_axis_threshold_um: 0.045

  # Upper and lower limits for the distance between objects (µm)
  # A null value means that the corresponding limit is not applied
  max_distance: null
  min_distance: null
```

Specify the input and output paths for your local environment. The remaining parameter values are those used for the analysis in this study.

Once the configuration is complete, run the Step1 script. The script exports an Excel file for each image containing the measurement data for the selected object pairs.

### Step2: Compilation of Excel files, data organization, and ratio calculation

Script: `Step2_shift_intensity_and_calculate_ratio.py`

This script combines the Excel files generated in Step1, organizes the data (including group assignment for each mouse), and calculates the ratio of Ch2 to Ch1 (Ch2/Ch1) for corresponding measurement parameters.

The path to the input folder for Step2 (`Step1_folder_path`) is automatically set in `config.yaml` when Step1 is run. No additional configuration is required.

The results of Step2 are saved in a CSV file.

### Step3: Object filtering and synapse classification

Script: `Step3_filter_edge_remove_and_group_n_m_synapses.py`

This script filters the data generated in Step2 to exclude object pairs containing objects unsuitable for quantitative analysis, such as objects that are too small or lie at the image edges. The remaining object pairs are then grouped, and synapses are classified according to the numbers of presynaptic and postsynaptic objects.

The path to the input file for Step3 (`Step2_csv_path`) is automatically set in `config.yaml` when Step2 is run. No additional configuration is required.

The results are exported as Excel and CSV files, including measurement data organized by experimental group, individual mouse, and synapse type, as well as synapse counts per image.

The resulting data can be used for statistical analysis with software such as GraphPad Prism.

A log file documenting the processing is also generated at each step.

## License

The code and associated documentation in this repository are distributed under the MIT License. See the [LICENSE](LICENSE) file for details.

The data in the `input_data` folder of this repository are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Notes

The code and documentation in this repository were developed with the assistance of ChatGPT and Codex (OpenAI).