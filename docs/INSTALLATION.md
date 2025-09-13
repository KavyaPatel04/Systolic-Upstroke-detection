# Installation Guide

This guide will help you set up the ECG Upstroke Detection project on your local machine.

## System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **Memory**: At least 4GB RAM (8GB+ recommended)
- **Storage**: At least 2GB free space
- **GPU**: CUDA-compatible GPU recommended (optional but highly recommended for training)

## Installation Methods

### Method 1: Using pip (Recommended)

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ecg-upstroke-detection.git
   cd ecg-upstroke-detection
   ```

2. **Create a virtual environment**
   ```bash
   # Using venv
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Method 2: Using conda

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ecg-upstroke-detection.git
   cd ecg-upstroke-detection
   ```

2. **Create conda environment**
   ```bash
   conda create -n ecg-upstroke python=3.9
   conda activate ecg-upstroke
   ```

3. **Install PyTorch with CUDA support (recommended)**
   ```bash
   # For CUDA 11.8
   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
   
   # For CPU only
   conda install pytorch torchvision torchaudio cpuonly -c pytorch
   ```

4. **Install other dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Data Setup

### PhysioNet Database Access

This project uses the MIT-BIH Arrhythmia Database from PhysioNet. You need to:

1. **Create a PhysioNet account**
   - Go to [https://physionet.org/](https://physionet.org/)
   - Sign up for a free account
   - Complete the required training modules

2. **Download the database**
   ```bash
   # Option 1: Using wfdb Python package
   python -c "import wfdb; wfdb.dl_database('mitdb', 'mitdb')"
   
   # Option 2: Manual download
   # Download from: https://physionet.org/content/mitdb/1.0.0/
   # Extract to the project directory
   ```

3. **Verify data structure**
   ```
   mitdb/
   ├── 100.atr
   ├── 100.dat
   ├── 100.hea
   ├── 101.atr
   ├── 101.dat
   ├── 101.hea
   └── ...
   ```

## Verification

### Test Installation

1. **Run unit tests**
   ```bash
   python -m pytest tests/
   ```

2. **Test data processing**
   ```bash
   python -c "from src.data import ECGUpstrokeDataset; print('Data module imported successfully')"
   ```

3. **Test model**
   ```bash
   python -c "from src.models import UpstrokeNet; model = UpstrokeNet(); print('Model created successfully')"
   ```

### Quick Start Test

1. **Run a quick training test**
   ```bash
   python scripts/train.py
   ```
   
   Note: This will download data from PhysioNet and may take some time.

## Troubleshooting

### Common Issues

1. **CUDA not available**
   ```
   Solution: Install PyTorch with CUDA support or use CPU-only version
   ```

2. **PhysioNet authentication error**
   ```
   Solution: Make sure you have completed PhysioNet training and have valid credentials
   ```

3. **Memory issues during training**
   ```
   Solution: Reduce batch size in configs/config.yaml or use CPU
   ```

4. **Import errors**
   ```
   Solution: Make sure virtual environment is activated and all dependencies are installed
   ```

### Platform-Specific Issues

#### Windows
- Use PowerShell or Command Prompt
- Make sure Python is added to PATH
- Use `venv\Scripts\activate` to activate virtual environment

#### macOS
- May need to install Xcode command line tools: `xcode-select --install`
- Use `source venv/bin/activate` to activate virtual environment

#### Linux
- Install Python development headers: `sudo apt-get install python3-dev`
- Use `source venv/bin/activate` to activate virtual environment

## Development Setup

### For Contributors

1. **Install development dependencies**
   ```bash
   pip install -r requirements.txt
   pip install pytest black flake8
   ```

2. **Set up pre-commit hooks (optional)**
   ```bash
   pip install pre-commit
   pre-commit install
   ```

3. **Run code formatting**
   ```bash
   black src/ scripts/
   flake8 src/ scripts/
   ```

## Docker Setup (Optional)

If you prefer using Docker:

1. **Create Dockerfile**
   ```dockerfile
   FROM python:3.9-slim
   
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   
   COPY . .
   CMD ["python", "scripts/train.py"]
   ```

2. **Build and run**
   ```bash
   docker build -t ecg-upstroke .
   docker run -v $(pwd)/data:/app/data ecg-upstroke
   ```

## Next Steps

After successful installation:

1. **Read the README.md** for project overview
2. **Check configs/config.yaml** for configuration options
3. **Run the training script** to train your first model
4. **Explore the inference script** for model evaluation

## Support

If you encounter issues:

1. Check the [GitHub Issues](https://github.com/yourusername/ecg-upstroke-detection/issues)
2. Create a new issue with detailed error information
3. Include your system information and error logs

---

**Note**: Replace `yourusername` with the actual GitHub username in the repository URL.
