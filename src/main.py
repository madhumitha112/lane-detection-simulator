"""
Simple batch processing script for lane detection.
For more options, use lane_detector.py with command-line arguments.
"""

import os
import cv2
from lane_detector import process_image


def main():
    """
    Batch process all images in sample_images directory.
    """
    input_dir = 'sample_images'
    output_dir = 'output'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Auto-detect image files
    try:
        all_files = os.listdir(input_dir)
        image_files = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        image_files.sort()
        
        if not image_files:
            print(f"No image files found in {input_dir}/")
            return
        
        print("=" * 60)
        print("Lane Detection - Batch Processing")
        print("=" * 60)
        print(f"Found {len(image_files)} images: {', '.join(image_files)}\n")
        
    except FileNotFoundError:
        print(f"Error: Directory '{input_dir}' not found!")
        return
    
    # Process each image
    success_count = 0
    error_count = 0
    
    for image_file in image_files:
        input_path = os.path.join(input_dir, image_file)
        output_filename = f"{os.path.splitext(image_file)[0]}_output.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"Processing: {image_file}")
        
        try:
            result = process_image(input_path)
            cv2.imwrite(output_path, result)
            print(f"✓ Saved to: {output_path}\n")
            success_count += 1
        except Exception as e:
            print(f"✗ Error: {str(e)}\n")
            error_count += 1
    
    print("=" * 60)
    print("Processing complete!")
    print(f"Success: {success_count} | Failed: {error_count}")
    print(f"Check '{output_dir}/' directory for results")
    print("=" * 60)


if __name__ == "__main__":
    main()