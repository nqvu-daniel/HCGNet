# HCGNet-PyG Data Preparation Guide

## Overview

HCGNet uses the **dMaSIF dataset** for protein surface learning tasks. The dataset contains:
- **Site Prediction**: Binding site identification on protein surfaces
- **Search**: Protein-protein interaction interface prediction

## Dataset Source

The data comes from the [dMaSIF repository](https://github.com/FreyrS/dMaSIF) which provides:
- Pre-processed protein structures (PDB files)
- Surface meshes (PLY files) 
- Interface labels for binding sites

## Data Structure

```
data/
├── raw/                          # Raw dMaSIF data
│   ├── 01-benchmark_pdbs/        # PDB structure files
│   │   ├── 1A0G_A.pdb
│   │   ├── 1A0G_B.pdb
│   │   └── ...
│   └── 01-benchmark_surfaces/    # Surface mesh files
│       ├── 1A0G_A.ply
│       ├── 1A0G_B.ply
│       └── ...
├── site_processed/               # Processed site prediction data
└── search_processed/             # Processed search data
```

## Download Instructions

### Option 1: Manual Download (Recommended)

1. **Visit the dMaSIF repository**: https://github.com/FreyrS/dMaSIF
2. **Download the benchmark dataset** following their instructions
3. **Extract to the correct structure**:
   ```bash
   mkdir -p data/raw/01-benchmark_pdbs
   mkdir -p data/raw/01-benchmark_surfaces
   # Extract PDB files to 01-benchmark_pdbs/
   # Extract PLY files to 01-benchmark_surfaces/
   ```

### Option 2: Automated Download (if available)

The dMaSIF authors may provide direct download links. Check their repository for:
- Zenodo links
- Google Drive links  
- Direct download scripts

## Required Files

Based on the train/test splits, you need these specific PDB structures:

### Site Prediction Task
**Training Set** (partial list):
- 1A0G_B, 1A0H_D, 1A22_A, 1A2K_AB, 1A6J_B, 1A79_C, 1AA7_A, 1ACB_I, 1AIH_D, 1ARZ_C, ...

**Test Set** (partial list):  
- 2FV2_C, 2QYO_A, 4LVN_A, 3DDM_B, 1ZCT_B, 2R87_A, 3OV3_B, 4DVG_B, 3LOU_C, 3SF5_D, ...

### Search Task
Similar PDB structures but organized for protein-protein interaction pairs.

## Data Processing

Once you have the raw data, run the processing scripts:

```bash
# For site prediction
python scripts/process_site_data.py

# For search task  
python scripts/process_search_data.py
```

## Alternative: Synthetic Data for Testing

If you can't get the full dMaSIF dataset immediately, you can test with synthetic data:

```bash
python scripts/generate_synthetic_data.py
```

This creates dummy protein structures for development and testing.

## Verification

After data preparation, verify your setup:

```bash
python scripts/verify_data.py
```

This checks:
- ✅ All required PDB/PLY files exist
- ✅ Data format is correct
- ✅ Train/test splits are valid
- ✅ Processing completed successfully

## Expected Performance

With the full dMaSIF dataset, you should achieve:
- **Site Prediction**: ROC-AUC ≥ 0.89
- **Search Task**: ROC-AUC ≥ 0.82

## Troubleshooting

**Missing Files**: Check the dMaSIF repository for updated download links
**Format Errors**: Ensure PDB/PLY files match the expected dMaSIF format
**Processing Fails**: Check CUDA/device compatibility in processing scripts

## Next Steps

1. Download the dMaSIF dataset
2. Run data processing scripts
3. Train your HCGNet-PyG model
4. Compare results with published benchmarks