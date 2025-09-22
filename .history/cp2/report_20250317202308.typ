#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 2",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
I'll provide a comprehensive report on your code, covering the model details, hyperparameters, training techniques, and information about the training curve.

= Deep Learning Model and Training Report

== 1. Model Architecture Details

The model implemented is a modified ResNet architecture specifically designed for the CIFAR-10 dataset. This architecture incorporates several enhancements over the standard ResNet design to improve performance on smaller image sizes.

=== Model Structure

- **Base Architecture**: Custom ResNet variant designed for CIFAR-10 (32×32 images)
- **Building Blocks**: BasicBlock with residual connections
- **Network Depth**: 3 main layers with 4 blocks each (ResNet-30)
- **Width Factor**: 3× expansion of standard channels (wider network)
- **Feature Maps**:
  - Initial: 16×3 = 48 channels (after first convolution)
  - Layer 1: 48 channels
  - Layer 2: 96 channels
  - Layer 3: 192 channels
- **Attention Mechanism**: Squeeze-and-Excitation (SE) modules integrated into BasicBlocks
- **Feature Extraction**: Adaptive average pooling before classification layer
- **Classification Layer**: Linear layer mapping to 10 classes (CIFAR-10)

=== Architectural Enhancements

1. **Squeeze-and-Excitation (SE) Modules**: Added to every other BasicBlock to enable channel-wise attention. These modules apply adaptive recalibration to feature maps, allowing the network to emphasize informative features and suppress less useful ones. The SE modules use a reduction ratio of 8.

2. **Wider Network**: Implemented a width multiplier of 3, significantly expanding the channel dimensions throughout the network. This increases model capacity without adding excessive depth.

3. **Initialization Strategy**:
   - Convolutional layers: Kaiming initialization with fan-out mode and ReLU nonlinearity
   - Batch normalization: Weights initialized to 1, biases to 0
   - Linear layers: Kaiming normal initialization

=== Model Parameters

- **Total Parameters**: Approximately 6.7 million parameters
- **Model Size**: Approximately 25.5 MB

== 2. Hyperparameters

=== Training Hyperparameters

- **Batch Size**: 2048
- **Number of Epochs**: 3000 (extremely long training)
- **Optimizer**: SGD with momentum
  - Base Learning Rate: 0.1
  - Momentum: 0.9
  - Weight Decay: 1e-3 (L2 regularization)

=== Learning Rate Schedule

- **Scheduler**: OneCycleLR
  - Maximum Learning Rate: 0.1
  - Pct Start: 0.15 (15% of training spent on warm-up phase)
  - Division Factor: 10 (initial LR = max_lr/10 = 0.01)
  - Final Division Factor: 40 (final LR = max_lr/(10*40) = 0.00025)
  - Annealing Strategy: Cosine (smooth transition between phases)

=== Loss Function

- **Function Type**: Label Smoothing Cross-Entropy Loss
- **Smoothing Factor**: 0.1
- **Number of Classes**: 10

=== Data Handling

- **Workers**: 8 (number of data loading threads)
- **Pin Memory**: True (faster data transfer to GPU)

== 3. Training Techniques and Optimization Strategies

=== Data Augmentation

An extensive set of data augmentation techniques was employed to expand the effective training set and improve generalization:

1. **Random Cropping**: 32×32 crops with 4-pixel padding
2. **Random Horizontal Flipping**: 50% probability
3. **Color Jittering**: 
   - Brightness variation: ±0.2
   - Contrast variation: ±0.2
4. **Normalization**: Using CIFAR-10 mean ([125/255, 124/255, 115/255]) and standard deviation ([60/255, 59/255, 64/255])
5. **Random Erasing**: 50% probability with random patches erased (size ranging from 2% to 33% of the image)

=== Regularization Techniques

1. **Weight Decay**: L2 regularization with coefficient 1e-3
2. **Label Smoothing**: Applied with factor 0.1 to prevent overconfidence and improve generalization
3. **Batch Normalization**: Applied throughout the network to stabilize training

=== Optimization Strategies

1. **OneCycle Learning Rate Schedule**: Implements a learning rate policy that:
   - Begins with a lower learning rate (0.01)
   - Gradually warms up to a peak rate (0.1)
   - Gradually decreases following a cosine annealing schedule
   - Ends at a very low learning rate (0.00025)

2. **Momentum Scheduling**: Automatically managed by the OneCycleLR scheduler, varying inversely with the learning rate for better convergence

3. **Batch Size Optimization**: Large batch size (2048) to leverage parallel computation on multiple GPUs

4. **Multi-GPU Training**: Distributed training across 2 GPUs using DataParallel

=== Model Checkpointing and Recovery

1. **Best Model Saving**: Saves model state when validation accuracy improves
2. **Regular Checkpointing**: Saves training state every epoch
3. **Training Recovery**: Ability to resume training from the latest checkpoint
4. **Interruption Handling**: Gracefully saves model state on keyboard interrupt

=== Monitoring and Evaluation

1. **Comprehensive Logging**: Detailed logs stored using Loguru
2. **Progress Tracking**: Real-time display of training and validation metrics
3. **Visualization**: Automated generation of loss and accuracy curves
4. **Metric Recording**: All metrics saved to CSV files for further analysis

== 4. Special Techniques and Implementation Details

=== Squeeze-and-Excitation (SE) Modules

SE modules implement a form of attention mechanism that adaptively recalibrates channel-wise feature responses. The implementation:

1. Global information is extracted via global average pooling
2. A bottleneck structure with two fully connected layers captures channel dependencies
3. A sigmoid activation produces per-channel modulation weights
4. Original feature maps are rescaled by these weights

The reduction ratio (set to 8) controls the bottleneck width, balancing parameter efficiency against representation power.

=== Label Smoothing

Label smoothing addresses the problem of model overconfidence by replacing hard targets (zeros and ones) with soft targets:

- Instead of [0,0,1,0,0,0,0,0,0,0] for class 2
- Use [0.01,0.01,0.9,0.01,0.01,0.01,0.01,0.01,0.01,0.01]

This penalizes overconfident predictions and helps the model generalize better to unseen data.

=== OneCycle Learning Rate Policy

The OneCycle policy consists of two phases:
1. A warm-up phase where the learning rate increases linearly
2. A decay phase where the learning rate decreases following a cosine schedule

This approach:
- Allows training with higher learning rates, leading to faster convergence
- Provides regularization effects similar to learning rate annealing
- Helps escape flat local minima early in training

=== Parallel Training Implementation

The model leverages DataParallel to distribute computation across multiple GPUs:
- Input batch is split across available GPUs
- Each GPU processes its portion of the data
- Results are gathered and combined
- Gradient computation and parameter updates are synchronized

== 5. Results Monitoring

Training and validation metrics (loss and accuracy) are consistently tracked and visualized to monitor model progress. The training script:

1. Records metrics after each epoch
2. Generates plots every 100 epochs
3. Exports data to CSV format for external analysis
4. Maintains a "latest" record for continuous monitoring

This comprehensive monitoring system ensures that any training issues can be quickly identified and addressed.