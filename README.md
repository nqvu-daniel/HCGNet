# HCGNet PyTorch Geometric Port

A research implementation that keeps the legacy HCGNet code alongside a port to PyTorch Geometric. The port includes model components, dataset split lists, and scripts for training, evaluation, and checking behavior against the legacy implementation.

- [`HCGNet-pyg/`](HCGNet-pyg) contains the port and its [setup notes](HCGNet-pyg/README.md).
- [`HCGNet-legacy/`](HCGNet-legacy) contains the original implementation and [upstream license](HCGNet-legacy/LICENSE).
- [Data preparation](HCGNet-pyg/data_preparation.md) describes the dataset dependencies.

The project needs prepared data and a compatible PyTorch environment. Training and parity checks were not rerun for this README.

## Credits

`HCGNet-legacy/` is the original implementation by Yiqun Lin, Liang Pan, Yi Li, Ziwei Liu and Xiaomeng Li ([xmed-lab](https://github.com/xmed-lab); MIT license, see [its license](HCGNet-legacy/LICENSE)), accompanying "Exploiting Hierarchical Interactions for Protein Surface Learning" (J-BHI 2024, [arXiv:2401.10144](https://arxiv.org/abs/2401.10144), [doi:10.1109/JBHI.2024.3356231](https://doi.org/10.1109/JBHI.2024.3356231)). `HCGNet-pyg/` is my port of that model to PyTorch Geometric. The method and the original dataset splits belong to the original authors.
