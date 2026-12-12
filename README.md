Skeletal Muscle Radiomics Worklow

This repository contains the core scripts used to run the radiomics workflow for distinguishing between children diagnosed with cerebral palsy and typically developing children. This includes feature extraction using PyRadiomics, a feature selection and ranking pipeline, a statistical analysis using a Mann-Whitney U test, and classification using RadiomiX. Additional scripts demonstrating how MuscleMap segmentation can be performed and adjustments used in the RadiomiX framework are also included. The goal is to allow easy reproducibility and future radiomic analysis using a similar workflow. 

No medical data is or should be included in this repository. The provided code can be implemented on medical data of different types but may have to be altered depending on data format.

### 01. Feature Extraction
**Script:** `01_feature_extraction.py`

Extracts radiomic features from an image and corresponding segmentation
mask using PyRadiomics. The image and mask must have matching spatial
geometry. The provided script demonstrates extraction for a single case
and can be extended to process multiple subjects and save the extracted
features to CSV files.


### 02. Feature Selection and Ranking
**Script:** `02_feature_selection_and_ranking_pipeline.py`

Performs feature selection and ranking across subject groups, muscles,
image contrasts, and sexes. The script takes extracted feature CSV files
as input and returns the most important features averaged across
cross-validation folds. Dataset-specific file naming and organization
may need to be adjusted.

### 03. Statistical Significance Analysis
**Script:** `03_statistical_significance.py`

Performs a Mann–Whitney U test on selected radiomic features to compare
two subject groups. The script is designed to use the highest-ranked
features identified during the feature selection stage and returns the
corresponding p-values.

### 04. RadiomiX Model Evaluation
**Script:** `04_classification.py`

Evaluates the selected radiomic features for group classification using
the RadiomiX framework. Performance metrics including AUC, accuracy, and
F1 score are reported for different model and parameter combinations.
The included RadiomiX configuration was adapted for the dataset used in
this study and to reduce computational cost.


### Additional Scripts

**`MuscleMap_segmentation.py`** — Generates automated muscle segmentation
masks from input images using MuscleMap.

**`radiomix_edit.py`** — Modified RadiomiX implementation adapted to the
dataset and workflow used in this study.

**`custom_params.json`** — Defines the custom parameter search space used
for RadiomiX model evaluation.
 
