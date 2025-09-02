# Neural Networks for Recognition

This repository contains the implementation of neural networks for handwritten character recognition and text extraction from images.

## Overview

This assignment implements a fully connected neural network from scratch using only NumPy, and applies it to recognize handwritten characters from the NIST-36 dataset (26 uppercase letters + 10 digits). The project culminates in a complete text extraction system that can parse handwritten text from images.

## Repository Structure

```
├── README.md                 # This file
├── assgn5.pdf               # Assignment specification
├── tzhang4.pdf              # Student writeup/report
├── zip.sh                   # Submission packaging script
├── python/                  # Main implementation directory
│   ├── nn.py               # Core neural network implementation
│   ├── run_q3.py           # Training script for basic network
│   ├── run_q4.py           # Advanced training with visualization
│   ├── run_q5.py           # Text extraction from images
│   ├── q5.py               # Letter detection functions
│   ├── util.py             # Utility functions
│   ├── q3_weights.pickle   # Saved model weights
│   └── *.png               # Training plots and visualizations
└── scripts/                # Data fetching and processing scripts
    ├── get_data.sh         # Main data download script
    ├── data.zip            # NIST-36 dataset
    ├── images.zip          # Test images for text extraction
    ├── fetch_flowers17.sh  # Flowers dataset (extra credit)
    ├── fetch_flowers102.sh # Extended flowers dataset
    └── flowers_partition.py # Dataset partitioning utility
```

## Key Features

### 1. Neural Network Implementation (`python/nn.py`)
- **Xavier Weight Initialization**: Proper weight initialization for stable training
- **Forward Propagation**: Sigmoid activation and softmax output layers
- **Backpropagation**: Complete gradient computation using chain rule
- **Training Loop**: Batch gradient descent with random mini-batches
- **Numerical Gradient Checking**: Verification of analytical gradients

### 2. Character Recognition (`python/run_q4.py`)
- Trains on NIST-36 dataset (36 classes: A-Z, 0-9)
- Single hidden layer with 64 units
- Achieves >75% validation accuracy
- Generates training/validation loss and accuracy plots
- Visualizes learned first-layer weights
- Creates confusion matrix for error analysis

### 3. Text Extraction System (`python/q5.py`, `python/run_q5.py`)
- **Image Preprocessing**: Denoising, thresholding, morphological operations
- **Character Detection**: Connected component analysis with bounding boxes
- **Text Assembly**: Groups characters into lines and sorts by reading order
- **End-to-End Pipeline**: Complete text extraction from handwritten images

## Getting Started

### Prerequisites
- Python 3.x
- NumPy
- SciPy
- scikit-image
- matplotlib
- (Optional) PyTorch for extra credit sections

### Setup
1. Clone or download this repository
2. Navigate to the `scripts/` directory
3. Run the data setup script:
   ```bash
   cd scripts/
   ./get_data.sh
   ```
   This will extract the NIST-36 dataset and test images.

### Running the Code

#### Basic Neural Network Training
```bash
cd python/
python run_q3.py
```
This runs the basic network implementation with synthetic data for testing.

#### Character Recognition Training
```bash
python run_q4.py
```
Trains the network on NIST-36 data and generates visualization plots.

#### Text Extraction
```bash
python run_q5.py
```
Runs the complete text extraction pipeline on test images.

## Implementation Details

### Neural Network Architecture
- **Input Layer**: 1024 units (32×32 flattened images)
- **Hidden Layer**: 64 units with sigmoid activation
- **Output Layer**: 36 units with softmax activation
- **Loss Function**: Cross-entropy loss
- **Optimization**: Mini-batch gradient descent

### Key Algorithms
1. **Xavier Initialization**: `Var[w] = 2/(n_in + n_out)`
2. **Sigmoid Activation**: `σ(x) = 1/(1 + exp(-x))`
3. **Softmax with Numerical Stability**: Uses `c = -max(x)` trick
4. **Backpropagation**: Chain rule implementation for gradient computation

### Text Extraction Pipeline
1. **Preprocessing**: Gaussian blur → bilateral denoising → Otsu thresholding
2. **Segmentation**: Connected component labeling
3. **Filtering**: Remove small components (area < 100 pixels)
4. **Classification**: Resize to 32×32 and classify with trained network
5. **Assembly**: Group by lines and sort by position

## Results

The implementation achieves:
- **Training Accuracy**: >90% on NIST-36 dataset
- **Validation Accuracy**: >75% on held-out data
- **Text Extraction**: Successfully extracts text from handwritten images with reasonable accuracy

Generated visualizations include:
- Training/validation loss curves
- Training/validation accuracy curves  
- First layer weight visualizations (showing learned features)
- Confusion matrices highlighting common misclassifications

## Files Description

### Core Implementation
- `nn.py`: Complete neural network implementation from scratch
- `util.py`: Helper functions for data loading and processing
- `run_q3.py`: Basic training loop with synthetic data
- `run_q4.py`: Full training pipeline with NIST-36 data
- `run_q5.py`: Text extraction application

### Data and Scripts
- `scripts/get_data.sh`: Downloads and extracts datasets
- `scripts/data.zip`: NIST-36 handwritten character dataset
- `scripts/images.zip`: Test images for text extraction
- `zip.sh`: Creates submission package

### Results and Outputs
- `*.png`: Training plots and visualizations
- `q3_weights.pickle`: Saved trained model weights

## Notes
- All implementations use only NumPy (no external ML libraries for core functionality)
- Code includes extensive comments and follows assignment specifications
- Numerical gradient checking validates analytical gradient computations
- Results demonstrate successful learning and generalization
