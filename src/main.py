"""
Main script to run lane detection on sample images.
"""

import os
import cv2
from lane_detector import process_image


def main():
    """
    Main execution function.
    Processes all images in sample_images/ and saves results to output/
    """
    # Define directories
    input_dir = "sample_images"
    output_dir = "output"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"Error: {input_dir} directory not found!")
        print("Please create the directory and add road images.")
        return
    
    # Get all image files
    image_files = [f for f in os.listdir(input_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"No images found in {input_dir}/")
        print("Please add .jpg, .jpeg, or .png files.")
        return
    
    print(f"Found {len(image_files)} image(s) to process...\n")
    
    # Process each image
    for image_file in image_files:
        input_path = os.path.join(input_dir, image_file)
        output_filename = f"{os.path.splitext(image_file)[0]}_output.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"Processing: {image_file}")
        
        try:
            # Process the image
            result = process_image(input_path)
            
            # Save result
            cv2.imwrite(output_path, result)
            
            print(f"✓ Saved to: {output_path}\n")
            
        except Exception as e:
            print(f"✗ Error processing {image_file}: {str(e)}\n")
    
    print("Processing complete!")
    print(f"Check the {output_dir}/ directory for results.")


if __name__ == "__main__":
    main()