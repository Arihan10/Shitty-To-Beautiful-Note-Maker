import os
from image_to_notes import ImageToNotesConverter

# Set your API keys here or as environment variables
OPENAI_API_KEY = "your-openai-api-key-here"  # Get from https://platform.openai.com/api-keys
REPLICATE_API_TOKEN = "your-replicate-token-here"  # Get from https://replicate.com/account/api-tokens

# Or use environment variables (recommended)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", OPENAI_API_KEY)
REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN", REPLICATE_API_TOKEN)

def process_single_image():
    """Example of processing a single image."""
    
    # Initialize the converter
    converter = ImageToNotesConverter(OPENAI_API_KEY, REPLICATE_API_TOKEN)
    
    # Path to your input image
    image_path = "path/to/your/image.jpg"  # Change this to your image path
    
    # Output directory (will be created if it doesn't exist)
    output_dir = "output"
    
    # Process the image
    try:
        markdown_path = converter.process_image(image_path, output_dir)
        print(f"Success! Markdown notes saved to: {markdown_path}")
        print(f"Cropped images saved to: {os.path.join(output_dir, 'images')}")
    except Exception as e:
        print(f"Error processing image: {e}")


def process_multiple_images():
    """Example of processing multiple images."""
    
    converter = ImageToNotesConverter(OPENAI_API_KEY, REPLICATE_API_TOKEN)
    
    # List of images to process
    images = [
        "image1.jpg",
        "image2.png",
        "lecture_notes.jpg"
    ]
    
    for i, image_path in enumerate(images):
        if os.path.exists(image_path):
            output_dir = f"output_{i+1}"
            print(f"\nProcessing {image_path}...")
            try:
                converter.process_image(image_path, output_dir)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        else:
            print(f"Image not found: {image_path}")


if __name__ == "__main__":
    # Run the single image example
    process_single_image()
    
    # Uncomment to process multiple images
    # process_multiple_images()