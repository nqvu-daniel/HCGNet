#!/bin/bash

# HCGNet-PyG Installation Script
# Automatically detects platform and installs appropriate PyTorch (with GPU/MPS/ROCm) + PyG (via PyPI) + dependencies

set -e  # Exit on any error

echo "🚀 HCGNet-PyG Installation Script"
echo "=================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print helpers
print_status() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Detect OS
detect_os() {
  if [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"; print_status "Detected macOS"
  elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"; print_status "Detected Linux"
  elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
    OS="windows"; print_status "Detected Windows"
  else
    print_error "Unsupported OS: $OSTYPE"; exit 1
  fi
}

# Detect Python (3.8+)
check_python() {
  if command -v python3 &>/dev/null; then
    PYTHON_CMD=python3; PIP_CMD=pip3
  elif command -v python &>/dev/null; then
    PYTHON_CMD=python; PIP_CMD=pip
  else
    print_error "Python not found! Install Python 3.8+ first."; exit 1
  fi

  PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
  MAJOR=$(cut -d. -f1 <<<"$PYTHON_VERSION")
  MINOR=$(cut -d. -f2 <<<"$PYTHON_VERSION")

  if (( MAJOR<3 || (MAJOR==3 && MINOR<8) )); then
    print_error "Python 3.8+ required, found $PYTHON_VERSION"; exit 1
  else
    print_status "Found Python $PYTHON_VERSION"
  fi
}

# Detect Accelerator and torch index
detect_accelerator() {
  ACCELERATOR=cpu; TORCH_INDEX=""

  if [[ "$OS" == "macos" ]]; then
    if [[ $(uname -m) == "arm64" ]]; then
      ACCELERATOR=mps; print_status "Apple Silicon detected - using MPS"
    else
      ACCELERATOR=cpu; print_status "Intel Mac detected - using CPU"
    fi

  elif [[ "$OS" == "linux" ]]; then
    if command -v nvidia-smi &>/dev/null; then
      CUDA_VERSION=$(nvidia-smi | grep -Po 'CUDA Version: \K[0-9]+\.[0-9]+')
      if [[ -n "$CUDA_VERSION" ]]; then
        print_status "NVIDIA GPU (CUDA $CUDA_VERSION) detected"
        if (( $(bc -l <<<"$CUDA_VERSION>=12.1") )); then
          ACCELERATOR=cu121; TORCH_INDEX="https://download.pytorch.org/whl/cu121"
        elif (( $(bc -l <<<"$CUDA_VERSION>=11.8") )); then
          ACCELERATOR=cu118; TORCH_INDEX="https://download.pytorch.org/whl/cu118"
        else
          print_warning "CUDA $CUDA_VERSION may not be fully supported; defaulting to cu118"
          ACCELERATOR=cu118; TORCH_INDEX="https://download.pytorch.org/whl/cu118"
        fi
      fi
    elif command -v rocm-smi &>/dev/null; then
      print_status "AMD GPU detected - using ROCm"
      ACCELERATOR=rocm; TORCH_INDEX="https://download.pytorch.org/whl/rocm5.6"
    else
      print_status "No GPU detected - using CPU"
    fi

  else # windows
    if command -v nvidia-smi &>/dev/null; then
      print_status "NVIDIA GPU detected on Windows"
      ACCELERATOR=cu121; TORCH_INDEX="https://download.pytorch.org/whl/cu121"
      print_warning "Ensure NVIDIA driver ≥ 551.xx is installed for CUDA support"
    else
      print_status "No GPU detected - using CPU"
    fi
  fi
}

# Install PyTorch (with GPU/MPS/ROCm support)
install_pytorch() {
  print_status "Installing PyTorch with backend: $ACCELERATOR"
  case "$ACCELERATOR" in
    cpu)
      $PIP_CMD install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
      ;;
    mps)
      $PIP_CMD install torch torchvision torchaudio
      ;;
    rocm|cu118|cu121)
      $PIP_CMD install torch torchvision torchaudio --index-url $TORCH_INDEX
      ;;
    *)
      print_error "Unknown accelerator: $ACCELERATOR"; exit 1
      ;;
  esac
  print_success "PyTorch installed"
}

# Install PyTorch Geometric (via PyPI)
install_pyg() {
  print_status "Installing PyTorch Geometric (PyPI)"
  $PIP_CMD install torch_geometric
  print_success "PyTorch Geometric installed"
}

# Install extras
install_extras() {
  print_status "Installing extras"
  $PIP_CMD install tqdm numpy scipy pandas
  print_success "Extras installed"
}

# Test everything
test_installation() {
  print_status "Testing installation..."
  cat > /tmp/test_hcgnet.py << 'EOF'
import torch, torch_geometric, numpy as np, scipy, tqdm
print(f"✓ PyTorch: {torch.__version__}")
print(f"✓ PyG:   {torch_geometric.__version__}")
print(f"✓ NumPy: {np.__version__}")
print(f"✓ SciPy: {scipy.__version__}")

if torch.cuda.is_available():
    print(f"✓ CUDA available: {torch.cuda.get_device_name()}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print("✓ MPS available")
else:
    print("✓ CPU backend available")

print("🎉 All good!")
EOF

  $PYTHON_CMD /tmp/test_hcgnet.py
  rm /tmp/test_hcgnet.py
}

# Main flow
main() {
  echo
  detect_os
  check_python
  detect_accelerator

  echo
  print_status "Summary: OS=$OS, Python=$PYTHON_VERSION, Backend=$ACCELERATOR"
  echo
  read -p "Continue with installation? (y/N): " -n 1 -r
  echo
  [[ ! $REPLY =~ ^[Yy]$ ]] && print_warning "Cancelled" && exit 0

  echo
  install_pytorch
  install_pyg
  install_extras
  echo
  test_installation

  print_success "🎉 HCGNet-PyG installation complete!"
  print_status "Run: python test_legacy_parity.py or demo.py"
}

main "$@"
