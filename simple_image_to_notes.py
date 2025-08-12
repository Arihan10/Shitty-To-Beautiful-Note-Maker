import os
import base64
import shutil
from pathlib import Path
import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class SimpleImageToNotes:
    def __init__(self, openai_api_key: str):
        """
        Initialize the converter with OpenAI API key.
        
        Args:
            openai_api_key: OpenAI API key for GPT-4o
        """
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        
    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 string for API calls."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def extract_text_from_image(self, image_path: str) -> str:
        """
        Use GPT-4o to extract all text and equations from image.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Extracted text with equations in LaTeX
        """
        base64_image = self.encode_image_to_base64(image_path)
        
        # prompt = """Extract EXACTLY what you see in the image. Do NOT add any introductory text, commentary, or explanations.

        # Rules:
        # 1. Start immediately with the actual content - no preambles like "Here is..." or "The image contains..."
        # 2. For equations, use proper LaTeX:
        #    - Inline math: $equation$
        #    - Display math: $$equation$$
        #    - Use standard LaTeX commands: \Omega for Ω, R_{eq} for subscripts, \frac{a}{b} for fractions
        # 3. For circuit diagrams: Simply note [Circuit diagram: brief description]
        # 4. Transcribe text EXACTLY as it appears
        # 5. DO NOT add phrases like "Note:", "Example:", or any editorial comments unless they're in the original
        
        # Output ONLY the raw content as if you're transcribing directly from the image."""

        system_prompt = """You are a LaTeX and Markdown formatting expert that transcribes all content in a given input image using proper Markdown formatting.

        # CRITICAL FORMATTING RULES:
        1. USE MARKDOWN FORMATTING:
           - Use ## for main titles/headings
           - Use ### for subheadings
           - Use **bold text** for emphasis and important terms
           - Use *italic text* for slight emphasis
           - Use - or * for bullet points
           - Use 1. 2. 3. for numbered lists
        2. For all equations, numbers, formulas: use proper LaTeX ($inline$ or $$display$$)
        3. For circuit diagrams: Use [Circuit diagram: brief description]
        4. When you see underlined text, use **bold** formatting
        5. When you see text that appears to be a title or header, use ## or ### markdown headers
        6. DO NOT add editorial comments unless they're in the original
        
        REMEMBER: You MUST apply proper Markdown formatting to make the content readable and well-structured."""

        user_prompt = """Transcribe all content from this image. Apply proper Markdown formatting (headers, bold, italics, lists) to match the visual hierarchy and emphasis in the original. Start directly with the content."""
        
        response = self.openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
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
    
    def process_image(self, image_path: str, output_dir: str = "output"):
        """
        Process an image to extract text and create markdown notes.
        
        Args:
            image_path: Path to the input image
            output_dir: Directory to save output files
        """
        print(f"Processing image: {image_path}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        images_dir = os.path.join(output_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        
        # Step 1: Extract text with GPT-4o
        print("Extracting text and equations with GPT-4o...")
        extracted_text = self.extract_text_from_image(image_path)
        print("Text extraction complete!")
        
        # Step 2: Copy original image to output folder
        image_filename = Path(image_path).name
        output_image_path = os.path.join(images_dir, f"original_{image_filename}")
        shutil.copy2(image_path, output_image_path)
        print(f"Original image saved to: {output_image_path}")
        
        # Step 3: Generate markdown document
        print("\nGenerating markdown document...")
        markdown_path = os.path.join(output_dir, "notes.md")
        
        # Create markdown content - just the extracted text plus image
        markdown_content = f"""{extracted_text}

---

## Original Image

![Original Image](images/original_{image_filename})
"""
        
        # Write markdown file
        with open(markdown_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print(f"✓ Markdown saved to {markdown_path}")
        
        return markdown_path


def main():
    # Configuration
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    
    if not OPENAI_API_KEY:
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    
    # Initialize converter
    converter = SimpleImageToNotes(OPENAI_API_KEY)
    
    # Process image
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        print("Usage: python simple_image_to_notes.py <image_path>")
        sys.exit(1)
    
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found")
        sys.exit(1)
    
    # Run the pipeline
    output_path = converter.process_image(image_path)
    print(f"\n✓ Processing complete! Check {output_path}")


if __name__ == "__main__":
    main()