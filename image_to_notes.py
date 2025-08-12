import os
import re
import base64
from io import BytesIO
from typing import List, Dict, Tuple
from PIL import Image
import openai
import replicate
from pathlib import Path
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class ImageToNotesConverter:
    def __init__(self, openai_api_key: str, replicate_api_token: str):
        """
        Initialize the converter with API keys.
        
        Args:
            openai_api_key: OpenAI API key for GPT-4o
            replicate_api_token: Replicate API token for Grounding DINO
        """
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        os.environ["REPLICATE_API_TOKEN"] = replicate_api_token
        
    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 string for API calls."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def extract_text_with_gpt4o(self, image_path: str) -> str:
        """
        Use GPT-4o to extract text/equations from image.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Extracted text with IMAGE markers
        """
        base64_image = self.encode_image_to_base64(image_path)
        
        prompt = """Please extract all text and equations from this image. 
        For any diagrams, circuits, or figures that cannot be represented as text, 
        mark them with 'IMAGE: [description] BBOX: [x1,y1,x2,y2]' where:
        - [description] is what the image contains
        - BBOX coordinates are the pixel locations: x1,y1 (top-left) and x2,y2 (bottom-right)
        
        Look at the image carefully and provide accurate bounding box coordinates for each circuit/diagram.
        
        For example: 'IMAGE: [circuit with resistors] BBOX: [100,50,400,200]'
        
        Format all equations in LaTeX.
        
        The output should be in the format:
        [text/equations]...
        IMAGE: [description] BBOX: [x1,y1,x2,y2]
        [more text/equations]...
        IMAGE: [another description] BBOX: [x1,y1,x2,y2]
        [more text]...
        
        Only use IMAGE markers for visual elements that cannot be represented as text or equations.
        Provide precise pixel coordinates for each circuit/diagram bounding box."""
        
        response = self.openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=4096
        )
        
        return response.choices[0].message.content
    
    def extract_images_with_coords(self, text: str) -> List[Dict]:
        """
        Extract image descriptions and bounding box coordinates from GPT-4o output.
        
        Args:
            text: Text containing IMAGE markers with BBOX coordinates
            
        Returns:
            List of dicts with 'description' and 'bbox' keys
        """
        # Pattern to extract IMAGE: [description] BBOX: [x1,y1,x2,y2]
        pattern = r'IMAGE:\s*\[(.*?)\]\s*BBOX:\s*\[(\d+),(\d+),(\d+),(\d+)\]'
        matches = re.findall(pattern, text)
        
        images = []
        for match in matches:
            description = match[0]
            x1, y1, x2, y2 = int(match[1]), int(match[2]), int(match[3]), int(match[4])
            images.append({
                'description': description,
                'bbox': (x1, y1, x2, y2)
            })
            print(f"    Found: {description} at ({x1},{y1},{x2},{y2})")
        
        return images
    
    def detect_circuit_with_position(self, image_path: str, description: str) -> Tuple[int, int, int, int]:
        """
        Detect a specific circuit using positional information from the description.
        
        Args:
            image_path: Path to the input image
            description: Description including position (e.g., "circuit at top")
            
        Returns:
            Bounding box tuple or None
        """
        # Extract positional information
        position_query = ""
        if "top" in description.lower():
            position_query = "top circuit diagram"
        elif "middle" in description.lower() or "center" in description.lower():
            position_query = "middle circuit diagram"  
        elif "bottom" in description.lower():
            position_query = "bottom circuit diagram"
        else:
            # Fallback to generic circuit
            position_query = "circuit diagram"
        
        print(f"    Using positional query: {position_query}")
        
        # Run Grounding DINO with positional query
        output = replicate.run(
            "adirik/grounding-dino:efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa",
            input={
                "image": open(image_path, "rb"),
                "query": position_query,
                "box_threshold": 0.2,
                "text_threshold": 0.2
            }
        )
        
        if output and 'detections' in output and len(output['detections']) > 0:
            # Get the best detection
            best_detection = max(output['detections'], key=lambda d: d['confidence'])
            bbox = best_detection['bbox']
            print(f"    Found circuit at: {bbox} with confidence {best_detection['confidence']}")
            return tuple(bbox)
        
        return None
    
    def detect_all_circuits(self, image_path: str) -> List[Tuple[int, int, int, int]]:
        """
        Detect all circuits in the image at once.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            List of bounding boxes sorted by vertical position
        """
        # Use multiple queries to find all circuits
        query = "circuit, resistor, diagram"
        
        print(f"    Detecting all circuits with query: {query}")
        
        # Run Grounding DINO
        output = replicate.run(
            "adirik/grounding-dino:efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa",
            input={
                "image": open(image_path, "rb"),
                "query": query,
                "box_threshold": 0.1,  # Lower threshold to detect more circuits
                "text_threshold": 0.1
            }
        )
        
        print(f"    Raw output: {output}")
        
        if output and 'detections' in output:
            img = Image.open(image_path)
            width, height = img.size
            
            # Filter out full-image detections and collect valid circuits
            circuits = []
            for detection in output['detections']:
                bbox = detection['bbox']
                box_width = bbox[2] - bbox[0]
                box_height = bbox[3] - bbox[1]
                box_area = box_width * box_height
                image_area = width * height
                
                # Skip only if it's basically the full image
                if box_area < 0.9 * image_area:
                    # Check if this box overlaps significantly with existing boxes
                    is_duplicate = False
                    for existing_bbox in circuits:
                        # Calculate overlap
                        x1 = max(bbox[0], existing_bbox[0])
                        y1 = max(bbox[1], existing_bbox[1])
                        x2 = min(bbox[2], existing_bbox[2])
                        y2 = min(bbox[3], existing_bbox[3])
                        
                        if x2 > x1 and y2 > y1:
                            overlap_area = (x2 - x1) * (y2 - y1)
                            bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                            existing_area = (existing_bbox[2] - existing_bbox[0]) * (existing_bbox[3] - existing_bbox[1])
                            # Check if they overlap more than 80% of either box
                            if overlap_area > 0.8 * min(bbox_area, existing_area):
                                is_duplicate = True
                                break
                    
                    if not is_duplicate:
                        circuits.append(tuple(bbox))
                        print(f"    Found circuit at: {bbox}")
            
            # Sort by vertical position (y_min)
            circuits.sort(key=lambda b: b[1])
            print(f"    Total unique circuits found: {len(circuits)}")
            return circuits
        
        return []
    
    def detect_and_crop_with_grounding_dino(self, image_path: str, description: str) -> Image.Image:
        """
        Use Grounding DINO to detect and crop an object from image.
        
        Args:
            image_path: Path to the input image
            description: Text description of what to detect
            
        Returns:
            Cropped PIL Image
        """
        # Use the full description as the query - no simplification
        query = description
        
        print(f"    Using query: {query}")
        
        # Run Grounding DINO via Replicate with correct version
        output = replicate.run(
            "adirik/grounding-dino:efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa",
            input={
                "image": open(image_path, "rb"),
                "query": query,
                "box_threshold": 0.3,
                "text_threshold": 0.25
            }
        )
        
        print(f"    Raw output: {output}")
        
        # Parse the output
        if output and 'detections' in output and len(output['detections']) > 0:
            # Filter out detections that are too large (likely the whole image)
            img = Image.open(image_path)
            width, height = img.size
            print(f"    Image size: {width}x{height}")
            
            valid_detections = []
            for detection in output['detections']:
                bbox = detection['bbox']
                box_width = bbox[2] - bbox[0]
                box_height = bbox[3] - bbox[1]
                box_area = box_width * box_height
                image_area = width * height
                
                # Skip if the detection covers more than 80% of the image
                if box_area < 0.8 * image_area:
                    valid_detections.append(detection)
                    print(f"    Valid detection: {detection}")
                else:
                    print(f"    Skipping full-image detection: {detection}")
            
            if valid_detections:
                # Get the highest confidence valid detection
                detection = max(valid_detections, key=lambda d: d['confidence'])
                bbox = detection['bbox']  # [x_min, y_min, x_max, y_max]
                print(f"    Selected detection: {detection}")
                print(f"    Bounding box: {bbox}")
                
                # Ensure coordinates are integers
                x_min, y_min, x_max, y_max = [int(coord) for coord in bbox]
                print(f"    Crop coordinates: ({x_min}, {y_min}, {x_max}, {y_max})")
                
                cropped = img.crop((x_min, y_min, x_max, y_max))
                cropped_width, cropped_height = cropped.size
                print(f"    Cropped size: {cropped_width}x{cropped_height}")
                
                return cropped
        
        return None
    
    def save_cropped_image(self, image: Image.Image, output_dir: str, index: int) -> str:
        """
        Save cropped image to file.
        
        Args:
            image: PIL Image to save
            output_dir: Directory to save the image
            index: Index for naming the file
            
        Returns:
            Path to saved image
        """
        os.makedirs(output_dir, exist_ok=True)
        filename = f"cropped_image_{index}.png"
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        return filepath
    
    def generate_markdown(self, text: str, cropped_images: Dict[str, str], output_path: str):
        """
        Generate final markdown document with text and images.
        
        Args:
            text: Text with IMAGE markers
            cropped_images: Dictionary mapping descriptions to image paths
            output_path: Path to save the markdown file
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Replace IMAGE markers with actual markdown image syntax
        result_text = text
        
        for description, image_path in cropped_images.items():
            # Try both formats: with and without brackets
            markers = [
                f"IMAGE: [{description}]",
                f"IMAGE: {description}"
            ]
            # Use relative path for markdown
            rel_path = os.path.relpath(image_path, os.path.dirname(output_path))
            markdown_image = f"\n\n![{description}]({rel_path})\n\n"
            
            for marker in markers:
                result_text = result_text.replace(marker, markdown_image)
        
        # Write to markdown file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result_text)
    
    def process_image(self, image_path: str, output_dir: str = "output"):
        """
        Main pipeline to process an image and generate markdown notes.
        
        Args:
            image_path: Path to the input image
            output_dir: Directory to save output files
        """
        print(f"Processing image: {image_path}")
        
        # Step 1: Extract text with GPT-4o (now with bounding boxes)
        print("Extracting text with GPT-4o...")
        extracted_text = self.extract_text_with_gpt4o(image_path)
        print(f"Extracted text:\n{extracted_text[:500]}...")  # Show first 500 chars
        
        # Step 2: Extract images with coordinates
        print("\nExtracting images with coordinates...")
        images_data = self.extract_images_with_coords(extracted_text)
        print(f"Found {len(images_data)} images to extract")
        
        # Step 3: Crop images using GPT-4o provided coordinates
        cropped_images = {}
        images_dir = os.path.join(output_dir, "images")
        img = Image.open(image_path)
        width, height = img.size
        print(f"Image dimensions: {width}x{height}")
        
        for i, img_data in enumerate(images_data):
            description = img_data['description']
            bbox = img_data['bbox']
            print(f"\nProcessing image {i+1}: {description}")
            
            x1, y1, x2, y2 = bbox
            print(f"  GPT-4o provided bbox: ({x1}, {y1}, {x2}, {y2})")
            
            # Validate coordinates
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(x1, min(x2, width))
            y2 = max(y1, min(y2, height))
            
            if x2 > x1 and y2 > y1:
                cropped = img.crop((x1, y1, x2, y2))
                saved_path = self.save_cropped_image(cropped, images_dir, i)
                cropped_images[description] = saved_path
                print(f"  ✓ Saved to {saved_path}")
            else:
                print(f"  ✗ Invalid bbox coordinates")
        
        # Step 4: Generate markdown document
        print("\nGenerating markdown document...")
        markdown_path = os.path.join(output_dir, "notes.md")
        
        # Need to update the markdown generation to handle the new format
        # Replace IMAGE: [description] BBOX: [coords] with just the image
        result_text = extracted_text
        for description, image_path in cropped_images.items():
            # Find and replace the full IMAGE marker with BBOX
            pattern = rf'IMAGE:\s*\[{re.escape(description)}\]\s*BBOX:\s*\[\d+,\d+,\d+,\d+\]'
            rel_path = os.path.relpath(image_path, os.path.dirname(markdown_path))
            # Use forward slashes for markdown compatibility
            rel_path = rel_path.replace('\\', '/')
            markdown_image = f"\n\n![{description}]({rel_path})\n\n"
            result_text = re.sub(pattern, markdown_image, result_text)
        
        # Write markdown
        os.makedirs(os.path.dirname(markdown_path), exist_ok=True)
        with open(markdown_path, 'w', encoding='utf-8') as f:
            f.write(result_text)
        
        print(f"✓ Markdown saved to {markdown_path}")
        
        return markdown_path


def main():
    # Configuration
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN")
    
    if not OPENAI_API_KEY:
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    if not REPLICATE_API_TOKEN:
        raise ValueError("Please set REPLICATE_API_TOKEN environment variable")
    
    # Initialize converter
    converter = ImageToNotesConverter(OPENAI_API_KEY, REPLICATE_API_TOKEN)
    
    # Process image
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        print("Usage: python image_to_notes.py <image_path>")
        sys.exit(1)
    
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found")
        sys.exit(1)
    
    # Run the pipeline
    output_path = converter.process_image(image_path)
    print(f"\n✓ Processing complete! Check {output_path}")


if __name__ == "__main__":
    main()