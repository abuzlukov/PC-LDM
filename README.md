# PC-LDM

Code repository for the paper **PC-LDM: Patch-based Co-occurrence Local Dissimilarity Maps for Texture Classification**.

## Overview

This repository reproduces the two stages of the pipeline:
- **Feature extraction** for the PC-LDM, the original LDM and baseline unary LBP-based descriptors.
- **Pairwise classification** evaluated on the extracted feature sets.

## Usage

### 1. Configuration

Define the pipeline settings in a `.json` file under `config/`:
- `output_dir`: directory where the `.parquet` feature data and the manifest are stored. 
- `common_params`: shared parameters PC-LDM, chunk sizes for multi-processing as well as data augmentation settings
- `datasets`: path to your locally downloaded benchmark datasets, to be compatible with ``src.utils.load_texture_dataset``
- ``runs``: experiments to compute. To run PC-LDM, LDM, and all baseline descriptors on a given dataset, set `"runs": {"name": "all", "enabled": true}`

Execute the main feature extraction script with 
```bash
python run_experiments.py --config path/to/your/config.json
```

### 2. Manifest `manifest.json`

During tests in this project, the pipeline separates feature extraction from classification using `manifest.json`. Feature extraction across multiple datasets is the main computational bottleneck: saving features once to a `.parquet`allows re-running the classification stage without recomputing descriptors. 

For each completed job, `manifest.json` logs such inforamation as exact hyper parameters (`job_params`), extraction runtime (`elapsed`), etc. This keeps feature files traceable.

### 3. Classification

Once the ``.parquet`` features are computed, run the pairwise classification stage: 
```bash
python run_classification.py --manifest path/to/your/manifest.json
```
