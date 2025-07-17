# HCGNet‑PyG: Modern PyTorch Geometric Port

## Overview

This is a **full‑feature** port of HCGNet to modern PyTorch 2 + PyTorch Geometric, maintaining complete compatibility with CUDA, MPS (Apple Silicon), and CPU backends. Unlike minimal implementations, this version restores all original paper capabilities while eliminating custom CUDA/C++ dependencies.

## Features Restored

### 🧬 **Multiscale + Chemistry Backbone**
- Atom‑level Self‑Attention (SA) and Set Abstraction + Downsampling (SA+DS)
- Surface multi‑radius Self‑Attention with Feature Propagation (FP)
- Atom‑to‑surface feature interpolation via pure‑PyTorch KNN

### 🧪 **KD‑Hydrophobicity Descriptors**
- Per‑atom scalar values from Kyte‑Doolittle hydrophobicity scale
- Integrated into atom feature embedding pipeline

### 🎯 **Complete Loss Functions**
- **Search Task**: Default pair loss with distance‑based positive/negative sampling
- **Site Task**: Combined Dice + Weighted Cross‑Entropy (ProteinSegLoss)

### 🔄 **Training‑Time Augmentations**
- Geometric transforms: Center, RandomRotation, RandomScale
- Pure‑PyTorch implementation (no SciPy dependencies)

### 📊 **Evaluation Utilities**
- ROC‑AUC computation
- Voting‑based site prediction evaluation
- Compatible with original paper metrics

## Installation

```bash
# Install PyTorch with your preferred CUDA version
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch-geometric

# Additional dependencies
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# For training
pip install tqdm
```

## Quick Start

### Training Search Model
```bash
python scripts/train_search.py
```

### Training Site Prediction Model  
```bash
python scripts/train_site.py
```

## Architecture

### Baseline Backend
```
Surface Points → PointNet++ (SA+FP) → Site/Search Heads
     ↑
Atom Features (via KNN interpolation)
```

### Multiscale+Chem Backend
```
Atoms → SA → SA+DS → FP ──┐
                          ├→ Atom‑to‑Surface Query
Surface → Multi‑radius SA → FP ──┘ → Fusion → Site/Search Heads
```

## Configuration

Models are configured via JSON files in `configs/`:

- `baseline.json`: Single‑scale PointNet++ backbone
- `search_multiscale+chem.json`: Full multiscale chemistry‑aware search
- `site_multiscale+chem.json`: Full multiscale chemistry‑aware site prediction

Example configuration:
```json
{
    "backbone": "multiscale+chem",
    "atom": {
        "linear": [64, 128],
        "radius": 3.0
    },
    "surf": {
        "radius": 1.2,
        "sa": [
            {"mlp": [128, 128, 256]},
            {"mlp": [256, 256, 512]}
        ],
        "fp": [
            [512, 256],
            [256, 128]
        ]
    },
    "fcn": {
        "mlp": [256, 128, 64]
    }
}
```

## Data Format

Expected input format for PDB data:
```python
pdb_dict = {
    'atom': {
        'xyz': torch.Tensor,      # (N, 3) coordinates
        'types': torch.Tensor     # (N, 6) one‑hot element types
    },
    'surface': {
        'xyz': torch.Tensor,      # (M, 3) surface coordinates  
        'curvatures': torch.Tensor # (M, 10) surface features
    },
    'residue': {  # Optional for multiscale
        'xyz': torch.Tensor       # (R, 3) residue coordinates
    }
}
```

## Device Compatibility

Automatic device selection with fallback:
1. **CUDA** (if available)
2. **MPS** (Apple Silicon)  
3. **CPU** (fallback)

## Key Differences from Original

### ✅ **Improvements**
- Pure PyTorch implementation (no custom CUDA kernels)
- Modern PyTorch Geometric operations
- Automatic mixed precision training
- Cross‑platform compatibility (CUDA/MPS/CPU)

### 🔄 **Maintained**
- Identical model architecture and capacity
- Original loss function formulations  
- Same feature extraction pipeline
- Compatible evaluation metrics

### ❌ **Removed Dependencies**
- Custom PointNet2 CUDA extensions
- SciPy geometric transforms
- Platform‑specific compilation requirements

## Performance Notes

- **Memory**: Slightly higher due to PyG graph operations
- **Speed**: Comparable on modern GPUs, improved CPU performance
- **Accuracy**: Maintains original model performance characteristics

## Contributing

This port maintains strict compatibility with the original HCGNet paper results. When contributing:

1. Preserve model architecture equivalence
2. Maintain cross‑platform compatibility
3. Use pure‑PyTorch implementations
4. Test on CUDA, MPS, and CPU backends

## License

Same as original HCGNet implementation.

## Citation

If using this modern port, please cite both the original HCGNet paper and acknowledge this PyTorch Geometric implementation.
