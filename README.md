# Nuc_Eccen_Zebrafish
Pipeline to analyse .tiff files produced from zebrafish myotome nuclei and cell boundary investigations, with main investigations into nuclear eccentricity and volume. Data from Mendieta-Serrano et. al, 2025.

This repository 

It includes the code used to complete the data generation and analysis parts of MS202's project (26/27).


### Data Inputs:
-Part 1: Nuclei segmentation and identification
.tiff files including raw files (ideally with separate channels for nuclei)
-Part 2: StatsTests.py
.tiff files including masks for each layer, produced by Cellpose

### Outputs:
-Part 1: .tiff files of nuclei masks, including nuclei property data that can be extracted
-Part 2: various statistical analyses results, Q-Q and violin plots

### Setting up the environment:
#### Cellpose requirements
We use Python version 3.12 and used Cellpose GUI and command line through the VScode interface.

#### Part 2 - Statistical Tests requirements
[see imports in imports section of notebooks)
-Can be run on Colab or cloud-hosted Jupyter Notebook services as well as your device.
