# ECG Systolic Upstroke Detection

A deep learning approach to detect systolic upstroke points in ECG signals using PyTorch. This project implements a lightweight CNN model to identify the precise timing of systolic upstroke events, which are crucial for cardiovascular analysis and diagnosis.

## 🎯 Project Overview

This project focuses on detecting systolic upstroke points in ECG signals, which represent the rapid rise in pressure during the cardiac cycle. The upstroke detection is performed using a convolutional neural network that processes ECG segments centered around R-peaks.

### Key Features

- **Deep Learning Model**: Lightweight CNN with only ~9K parameters
- **PhysioNet Integration**: Uses MIT-BIH Arrhythmia Database for training and testing
- **Robust Preprocessing**: R-peak detection and signal segmentation
- **Comprehensive Evaluation**: Multiple metrics including MAE, RMSE, and accuracy within time windows
- **Modular Design**: Clean, organized codebase with separate modules for data, models, and utilities

## 📊 Results

The model achieves the following performance on unseen test data:

- **MAE**: ~22.24 ms (8.006 samples @ 360 Hz)
- **RMSE**: ~31.13 ms (11.206 samples @ 360 Hz)
- **Within ±10 ms**: 36.3%
- **Within ±20 ms**: 60.2%

## 🏗️ Project Structure

```
ecg-upstroke-detection/
├── src/                          # Source code
│   ├── data/                     # Data processing modules
│   │   ├── __init__.py
│   │   ├── dataset.py           # PyTorch dataset class
│   │   └── processing.py        # ECG processing functions
│   ├── models/                   # Neural network models
│   │   ├── __init__.py
│   │   └── upstroke_net.py      # UpstrokeNet CNN model
│   ├── utils/                    # Utility functions
│   │   ├── __init__.py
│   │   ├── config.py            # Configuration utilities
│   │   └── training.py          # Training and evaluation functions
│   └── visualization/            # Plotting utilities
│       ├── __init__.py
│       └── plots.py             # Visualization functions
├── scripts/                      # Executable scripts
│   └── train.py                 # Main training script
├── configs/                      # Configuration files
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── data/                         # Data directories
│   ├── raw/                     # Raw ECG data
│   ├── processed/               # Processed data
│   └── segments/                # ECG segments
│       ├── train/               # Training segments
│       └── test/                # Test segments
├── artifacts/                    # Model artifacts and results
├── models/                       # Saved models
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Access to PhysioNet database

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ecg-upstroke-detection.git
   cd ecg-upstroke-detection
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download PhysioNet data**
   ```bash
   # You'll need to download the MIT-BIH Arrhythmia Database
   # from PhysioNet and place it in the project directory
   # The database should be accessible as 'mitdb/'
   ```

### Usage

1. **Train the model**
   ```bash
   python scripts/train.py
   ```

2. **View results**
   - Training plots will be displayed during training
   - Model artifacts will be saved in the `artifacts/` directory
   - Evaluation results will be printed to console

## 🔬 Methodology

### Data Processing

1. **ECG Signal Loading**: Load ECG records from PhysioNet MIT-BIH database
2. **R-peak Detection**: Use NeuroKit2 to detect R-peaks in ECG signals
3. **Segment Extraction**: Extract 400ms segments (100ms before + 300ms after R-peak)
4. **Upstroke Labeling**: Find maximum derivative in post-R region (10-150ms after R-peak)
5. **Normalization**: Apply z-score standardization to segments

### Model Architecture

The UpstrokeNet model consists of:
- **3 Convolutional Layers**: 1D convolutions with batch normalization and ReLU activation
- **Max Pooling**: Downsampling between convolutional layers
- **Global Average Pooling**: Final feature aggregation
- **Fully Connected Layer**: Single output with sigmoid activation
- **Total Parameters**: ~9,217 parameters

### Training Configuration

- **Optimizer**: Adam with learning rate 1e-3
- **Loss Function**: Mean Squared Error (MSE)
- **Scheduler**: ReduceLROnPlateau with factor 0.5
- **Batch Size**: 32
- **Epochs**: 20
- **Train/Val Split**: 80/20

## 📈 Evaluation Metrics

The model is evaluated using several metrics:

- **MAE (Mean Absolute Error)**: Average absolute difference in milliseconds
- **RMSE (Root Mean Square Error)**: Square root of mean squared error
- **Accuracy within ±10ms**: Percentage of predictions within 10ms of ground truth
- **Accuracy within ±20ms**: Percentage of predictions within 20ms of ground truth

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ scripts/
flake8 src/ scripts/
```

### Adding New Features

1. Add new modules to appropriate `src/` subdirectories
2. Update `__init__.py` files to export new functions/classes
3. Add tests in `tests/` directory
4. Update documentation as needed

## 📚 Dependencies

### Core Dependencies
- **PyTorch**: Deep learning framework
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Matplotlib**: Plotting and visualization
- **SciPy**: Scientific computing
- **Scikit-learn**: Machine learning utilities

### ECG Processing
- **WFDB**: PhysioNet database access
- **NeuroKit2**: ECG signal processing and R-peak detection

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Kavya Patel**
- Email: kavyapatel011104@gmail.com
- GitHub: [@yourusername](https://github.com/yourusername)

## 🙏 Acknowledgments

- **PhysioNet**: For providing the MIT-BIH Arrhythmia Database
- **NeuroKit2**: For ECG signal processing capabilities
- **PyTorch Team**: For the excellent deep learning framework

## 📖 References

1. Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals.
2. Makowski, D., et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing.

## 🔮 Future Work

- [ ] Implement attention mechanisms for better temporal modeling
- [ ] Add support for multi-lead ECG processing
- [ ] Develop real-time inference capabilities
- [ ] Create web interface for model deployment
- [ ] Add support for other ECG databases
- [ ] Implement uncertainty quantification

---

**Note**: This project is for research and educational purposes. For clinical applications, please ensure proper validation and regulatory compliance.
