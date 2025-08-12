# Image to Notes Converter

Automatically extract text, equations, and circuits from images to create structured markdown notes.

## Quick Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get API Keys

- **OpenAI API Key**: Get from [OpenAI Platform](https://platform.openai.com/api-keys)
- **Replicate API Token**: Get from [Replicate Account](https://replicate.com/account/api-tokens)

### 3. Set Environment Variables

**Windows (Command Prompt):**
```cmd
set OPENAI_API_KEY=your-openai-api-key
set REPLICATE_API_TOKEN=your-replicate-token
```

**Windows (PowerShell):**
```powershell
$env:OPENAI_API_KEY="your-openai-api-key"
$env:REPLICATE_API_TOKEN="your-replicate-token"
```

**Linux/Mac:**
```bash
export OPENAI_API_KEY="your-openai-api-key"
export REPLICATE_API_TOKEN="your-replicate-token"
```

## Usage

### Command Line
```bash
python image_to_notes.py path/to/your/image.jpg
```

### Python Script
```python
from image_to_notes import ImageToNotesConverter

converter = ImageToNotesConverter(openai_api_key, replicate_token)
converter.process_image("image.jpg", "output")
```

## Output

The program creates:
- `output/notes.md` - Markdown document with extracted text and embedded images
- `output/images/` - Folder containing cropped circuit/diagram images

## How It Works

1. **Text Extraction**: GPT-4o analyzes the image and extracts all text/equations
2. **Circuit Detection**: Identifies circuits/diagrams and marks their locations
3. **Image Cropping**: Grounding DINO detects and crops the circuits
4. **Document Generation**: Creates a markdown file with text and embedded images

## Example

Input: A photo of handwritten notes with equations and circuit diagrams

Output:
- Markdown file with LaTeX equations
- Cropped images of circuits embedded at the correct positions
- Properly formatted document ready for further editing