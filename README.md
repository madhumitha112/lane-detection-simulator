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

## Project Structure
```
lane-detection-simulator/
├── sample_images/       # Input test images
├── output/             # Processed results
├── src/
│   ├── lane_detector.py  # Core lane detection logic
│   └── main.py          # Batch processing script
├── README.md
└── requirements.txt
```
## Testing

Run unit tests:
```bash
python tests/test_lane_detector.py
```

Run all tests with test runner:
```bash
python tests/run_tests.py
```

Tests cover:
- Region of Interest masking
- Canny edge detection
- Line drawing functionality
- Full processing pipeline
- Sample image validation

## How It Works
1. Converts video to grayscale
2. Applies Canny edge detection
3. Defines region of interest (trapezoid)
4. Uses Hough transform to detect lines
5. Overlays detected lanes on original video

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

## Results

### Before vs After

| Original | Lane Detection |
|----------|----------------|
| ![Original](sample_images/road1.jpg) | ![Detected](output/road1_output.jpg) |
| ![Original](sample_images/road3.jpg) | ![Detected](output/road3_output.jpg) |

The system successfully detects lane markings in various road conditions.

## Author
Madhumitha - Portfolio Project