#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning Model and Training Report",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)

# CIFAR-10 Classification Model Report

## 1. Model Architecture Details

The model is a custom convolutional neural network based on residual network principles, designed to classify CIFAR-10 images that have been upscaled to 128x128 pixels.

### Base Architecture
- **Input**: 3-channel RGB images (128x128 pixels)
- **Initial Layers**:
  - Initial Convolution: 3→64 channels (3×3 kernel, stride 1, padding 1)
  - Batch Normalization and ReLU Activation
  - Max Pooling: 2×2, stride 2 (reduces dimensions to 64×64)

### Residual Blocks
The network consists of three main layers of residual blocks:

1. **Layer 1**: 3× BasicBlock (64→128 channels)
   - Followed by 2×2 max pooling (reduces to 32×32)

2. **Layer 2**: 3× BasicBlock (128→256 channels)
   - Followed by 2×2 max pooling (reduces to 16×16)

3. **Layer 3**: 3× Bottleneck Block (256→512 channels)
   - Bottleneck ratio: 4 (reduces internal channels to 128)
   - Followed by 2×2 max pooling (reduces to 8×8)

### Final Layers
- Adaptive Average Pooling: Reduces spatial dimensions to 1×1
- Dropout: 25% dropout rate for regularization
- Fully Connected Layer: 512→10 for final classification

### Block Designs

#### BasicBlock
- Two 3×3 convolutional layers with batch normalization and ReLU
- Skip connection (identity or 1×1 convolution if dimensions change)

#### Bottleneck
- 1×1 convolution to reduce channels
- 3×3 convolution for feature processing
- 1×1 convolution to restore channels
- Skip connection similar to BasicBlock

### Weight Initialization
- Convolutional layers: Kaiming initialization (fan_out, ReLU)
- Batch Normalization: Weights set to 1, biases to 0

## 2. Hyperparameters

### Training Hyperparameters
- **Batch Size**: 256 (adjusted based on available GPUs)
- **Number of Epochs**: 200 (maximum)
- **Optimizer**: SGD with momentum
  - Initial Learning Rate: 0.1
  - Momentum: 0.9
  - Weight Decay: 5e-4 (L2 regularization)
- **Loss Function**: Cross-Entropy Loss

### Learning Rate Schedule
- Cosine Annealing Learning Rate scheduler
- T_max: 200 (matches max epochs)

### Early Stopping Parameters
- Patience: 20 epochs without improvement
- Target accuracy threshold: 95% (training stops if reached)

### Data Processing
- **Normalization**: 
  - Mean: [125/255, 124/255, 115/255]
  - Standard Deviation: [60/255, 59/255, 64/255]

## 3. Training Techniques and Optimizations

### Data Augmentation
- **Random Crop**: 128×128 with 4-pixel padding
- **Random Horizontal Flip**: 50% probability
- **Color Jitter**:
  - Brightness: ±20%
  - Contrast: ±20%
  - Saturation: ±10%

### Performance Optimization
- **Mixed Precision Training**: Using PyTorch AMP for faster training
  - GradScaler for loss scaling
  - Autocast for reduced precision computations
- **Multi-GPU Training**: DataParallel implementation
  - Automatic batch size adjustment per GPU
  - Synchronized gradient updates

### Training Robustness
- **Random Seed**: Set to 42 for reproducibility
- **Model Checkpointing**:
  - Regular model state saving
  - Best model preservation based on validation accuracy
- **Metrics Tracking**:
  - Training/validation loss and accuracy
  - Learning rate monitoring
  - Visual progress tracking (loss and accuracy curves)

### Regularization Techniques
- **Dropout**: 25% in the final classification layer
- **Weight Decay**: 5e-4 in optimizer
- **Batch Normalization**: Applied throughout the network

### Convergence Strategies
- **Early Stopping**: Prevents overfitting by monitoring validation accuracy
- **Performance Target**: Training stops at 95% validation accuracy
- **Final Evaluation**: Best model evaluated on validation set

### Implementation Details
- **Workers**: 8 workers for data loading
- **Pin Memory**: Enabled for faster GPU data transfer
- **Progress Monitoring**: tqdm progress bars with real-time metrics
- **Visual Analysis**: Automated plotting of training/validation metrics

The model combines established CNN architecture principles with modern training techniques to efficiently classify CIFAR-10 images with high accuracy.

== 6. The Training Curves
#image("training_metrics_20250317_053617.png")

