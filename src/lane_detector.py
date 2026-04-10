"""
Lane Detection Module
Implements core computer vision functions for detecting lane markings in road images.
"""

import cv2
import numpy as np


def convert_to_grayscale(image):
    """
    Convert color image to grayscale.
    
    Args:
        image: BGR color image (OpenCV format)
    
    Returns:
        Grayscale image
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(image, kernel_size=5):
    """
    Apply Gaussian blur to reduce noise.
    
    Args:
        image: Input image
        kernel_size: Size of Gaussian kernel (must be odd number)
    
    Returns:
        Blurred image
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def detect_edges(image, low_threshold=50, high_threshold=150):
    """
    Detect edges using Canny edge detection.
    
    Args:
        image: Input grayscale image
        low_threshold: Lower threshold for edge detection
        high_threshold: Upper threshold for edge detection
    
    Returns:
        Binary image with detected edges
    """
    return cv2.Canny(image, low_threshold, high_threshold)


def region_of_interest(image):
    """
    Apply mask to keep only the region where lanes are expected.
    
    Args:
        image: Input edge-detected image
    
    Returns:
        Masked image showing only region of interest
    """
    height, width = image.shape
    
    # Define trapezoid polygon for region of interest
    # Bottom-left, top-left, top-right, bottom-right
    polygon = np.array([[
        (int(width * 0.1), height),           # Bottom-left
        (int(width * 0.4), int(height * 0.6)), # Top-left
        (int(width * 0.6), int(height * 0.6)), # Top-right
        (int(width * 0.9), height)            # Bottom-right
    ]], dtype=np.int32)
    
    # Create black mask
    mask = np.zeros_like(image)
    
    # Fill polygon with white
    cv2.fillPoly(mask, polygon, 255)
    
    # Apply mask to image
    masked_image = cv2.bitwise_and(image, mask)
    
    return masked_image


def detect_lines(image):
    """
    Detect lines using Hough Line Transform.
    
    Args:
        image: Binary edge-detected image
    
    Returns:
        Array of detected lines (or None if no lines found)
    """
    # Hough Line Transform parameters
    rho = 2              # Distance resolution in pixels
    theta = np.pi / 180  # Angular resolution in radians (1 degree)
    threshold = 50       # Minimum number of votes
    min_line_length = 40 # Minimum line length
    max_line_gap = 100   # Maximum gap between line segments
    
    lines = cv2.HoughLinesP(
        image,
        rho,
        theta,
        threshold,
        np.array([]),
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )
    
    return lines


def draw_lines(image, lines, color=(0, 255, 0), thickness=5):
    """
    Draw detected lines on the image.
    
    Args:
        image: Original image to draw on
        lines: Array of detected lines
        color: Line color in BGR format (default: green)
        thickness: Line thickness in pixels
    
    Returns:
        Image with lines drawn
    """
    if lines is None:
        return image
    
    # Create a copy to draw on
    line_image = np.zeros_like(image)
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(line_image, (x1, y1), (x2, y2), color, thickness)
    
    # Combine original image with line image
    result = cv2.addWeighted(image, 0.8, line_image, 1.0, 0.0)
    
    return result


def process_image(image_path):
    """
    Complete lane detection pipeline.
    
    Args:
        image_path: Path to input road image
    
    Returns:
        Processed image with detected lanes
    """
    # Read image
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Step 1: Convert to grayscale
    gray = convert_to_grayscale(image)
    
    # Step 2: Apply Gaussian blur
    blurred = apply_gaussian_blur(gray)
    
    # Step 3: Detect edges
    edges = detect_edges(blurred)
    
    # Step 4: Apply region of interest mask
    roi = region_of_interest(edges)
    
    # Step 5: Detect lines
    lines = detect_lines(roi)
    
    # Step 6: Draw lines on original image
    result = draw_lines(image, lines)
    
    return result