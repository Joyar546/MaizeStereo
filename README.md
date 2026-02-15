# MaizeStereo: 2D Gaussian Splatting-Driven Stereo Foundation Model for In-Field Proximal 3D Maize Phenotyping

This project introduces **MaizeStereo**, a method leveraging 2D Gaussian Splatting (2DGS) to generate high-quality stereo datasets for maize phenotyping. By reconstructing scenes with real-world scale and rendering stereo pairs, we facilitate the training and evaluation of stereo matching models, specifically adapting foundation models like FoundationStereo for agricultural environments.

![MaizeStereo](assets/overview.png)

## Overview

The workflow consists of three main stages:
1.  **Sparse Reconstruction & Scaling**: Multi-view images are processed to create a sparse reconstruction with accurate real-world scale.
2.  **2DGS Training**: A 2D Gaussian Splatting model is trained on the metric-scaled scene.
3.  **Stereo Rendering**: High-fidelity stereo image pairs and disparity maps are rendered based on a specific baseline.
4.  **Stereo Matching**: The rendered data is used to fine-tune/evaluate stereo matching models (e.g., FoundationStereo).

## Project Structure

*   **`2d-gaussian-splatting/`**: Contains the modified 2DGS codebase.
    *   `convert_stereo.py`: Script for sparse reconstruction from multi-view inputs, incorporating real-world scale adjustment.
    *   `render_stereo.py`: Script for rendering stereo pairs and ground truth disparity maps using the trained 2DGS model.
*   **`OpenStereo/`**: Contains the stereo matching framework.
    *   `cfgs/foundationstereo/fstereo_custom.yaml`: Configuration file for training and inference of the FoundationStereo model used in this project.
*   **`data/`**: Sample data including:
    *   Left/Right stereo views.
    *   Ground truth disparity maps.
    *   Disparity maps estimated by FoundationStereo.
    *   Point cloud models with semantic information.

## Getting Started

### 1. Environment Setup

*   **2D Gaussian Splatting**: Please refer to the [2d-gaussian-splatting/README.md](2d-gaussian-splatting/README.md) for installation instructions.
*   **OpenStereo**: Please refer to the [OpenStereo/README.md](OpenStereo/README.md) for environment setup and dependencies.

### 2. Data Preparation & Scaling (`convert_stereo.py`)

Compute accurate camera poses and scale the scene to real-world metrics using stereo baseline constraints.

```bash
python 2d-gaussian-splatting/convert_stereo.py -s <path_to_dataset> --baseline <baseline_in_meters>
```

### 3. Training 2DGS

Train the 2D Gaussian Splatting model on the processed dataset suitable for thin structures like maize leaves.

```bash
python 2d-gaussian-splatting/train.py -s <path_to_dataset>
```

### 4. Stereo Rendering (`render_stereo.py`)

Render novel stereo views and corresponding disparity maps.

```bash
python 2d-gaussian-splatting/render_stereo.py -m <path_to_trained_model>
```

### 5. Stereo Matching Evaluation (OpenStereo)

Use the rendered data to train or evaluate the stereo matching model. The configuration for the FoundationStereo model adapted for this project is located at:

`OpenStereo/cfgs/foundationstereo/fstereo_custom.yaml`

## Model Weights

The weights for the **FoundationStereo** model trained in this paper are available at:

[Coming soon...]



