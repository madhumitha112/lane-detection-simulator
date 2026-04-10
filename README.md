# Lane Detection Simulator

A simple ADAS lane detection system using computer vision techniques.

## Overview
This project detects lane markings in road images using edge detection and Hough transform algorithms.

## Requirements
- Python 3.8+
- OpenCV
- NumPy

## Installation

1. Clone the repository
```bash
git clone <your-repo-url>
cd lane-detection-simulator
```

2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage

Place road images in `sample_images/` directory, then run:

```bash
python src/main.py
```

Output images with detected lanes will be saved in `output/` directory.

## How It Works
1. **Grayscale Conversion** - Simplifies image processing
2. **Gaussian Blur** - Reduces noise
3. **Canny Edge Detection** - Identifies edges in the image
4. **Region of Interest** - Focuses on road area
5. **Hough Transform** - Detects straight lines (lane markings)
6. **Lane Overlay** - Draws detected lanes on original image

## Limitations
- Works best with clear lane markings
- Requires well-lit conditions
- Does not handle curved lanes well

## Author
Madhumitha - Portfolio Project