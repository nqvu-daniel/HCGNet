from setuptools import setup, find_packages

setup(
    name="hcgnet-pyg",
    version="2.0.0",
    description="Modern PyTorch Geometric port of HCGNet with full feature parity",
    author="HCGNet-PyG Contributors", 
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torch-geometric>=2.3.0", 
        "torch-scatter>=2.1.0",
        "torch-sparse>=0.6.17",
        "torch-cluster>=1.6.1",
        "torch-spline-conv>=1.2.2",
        "tqdm>=4.64.0"
    ],
    extras_require={
        "dev": ["pytest", "black", "flake8"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research", 
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
