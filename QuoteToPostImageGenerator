import os
import requests
import anthropic
import openai
from dotenv import load_dotenv
import time
from PIL import Image, ImageDraw, ImageFont
import textwrap # <-- NEW LIBRARY for better text wrapping

# === CONFIGURATION & CREDENTIALS ===
load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OUTPUT_FOLDER = "PY_Outputs"

# --- Content ---
QUOTE = "Every now and then, look beyond those beautiful crashing waves and feel the stillness of the horizon"
BRAND_DESCRIPTION = (
    "Heart School Community is about people of diverse backgrounds coming together for good company, "
    "to learn meditation for the first time or reinvigorate their existing practice. "
    "It's about learning to clear away that which becomes between us and our truest selves. "
    "The vibe is somewhat structured like a Zen dojo, but lighter and more casual like a bon fire gathering at the beach."
)

# --- Styling Parameters ---
TEXT_COLOR = (255, 223, 0)  # Yellow (RGB) - changed from "white"
BOX_COLOR = (255, 255, 255) # White (RGB)
BOX_ALPHA = 76 # 30% opacity (0.30 * 255 ≈ 76)
BOX_PADDING = 40 # Reduced padding
BOX_RADIUS = 30 # Corner radius for the box
FONT_SIZE = 36 # Reduced from 60 to make text smaller
LINE_SPACING = 1.4 # Slightly increased for better readability
MAX_CHAR_WIDTH = 35 # Reduced to create narrower text blocks
TARGET_IMAGE_COVERAGE = 0.20 # 20% of total image area

# === Helper Function: Find Font ===
def find_font_path(font_name="Arial.ttf"):
    # Common Mac/Linux path
    if os.path.exists(f"/System/Library/Fonts/Supplemental/{font_name}"):
        return f"/System/Library/Fonts/Supplemental/{font_name}"
    # Common Windows path
    elif os.path.exists(f"C:/Windows/Fonts/{font_name}"):
        return f"C:/Windows/Fonts/{font_name}"
    # Fallback
    return font_name

# === STEP 1: PROMPT ENGINEERING (Anthropic Claude 3.5 Sonnet) ===
def get_image_prompt_from_llm(brand_desc: str, quote: str) -> str:
    """Uses Claude 3.5 Sonnet to write a high-signal, text-free prompt."""
    print("\n" + "="*80)
    print("🧠 STEP 1: GENERATING IMAGE PROMPT WITH CLAUDE 3.5 SONNET")
    print("="*80)
    
    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY not found in .env file.")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # --- UPDATED SYSTEM INSTRUCTION ---
    system_instruction = (
        "You are an expert prompt engineer for photorealistic AI image generation models (like DALL-E 3). "
        "Your task is to convert abstract brand and quote concepts into a single, cohesive, highly-detailed visual prompt. "
        "CRITICAL RULE: The prompt MUST result in an image with ABSOLUTELY NO TEXT, WORDS, OR LETTERS OF ANY KIND. "
        "The scene must be composed with a **CLEAR, uncluttered central area** to ensure maximum contrast and readability for a centered text overlay. "
        "Ensure the composition is balanced and draws the eye to the center."
        "The output must be a single, descriptive paragraph, optimized for artistic impact."
    )

    user_content = f"""
Brand Description: {brand_desc}
Quote to evoke: {quote}

Write the final, single-paragraph image prompt below.
"""
    
    print("📤 Sending request to Claude API...")
    
    try:
        response = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=2048,
            system=system_instruction,
            messages=[
                {"role": "user", "content": user_content}
            ]
        )
    except anthropic.APIError as e:
        print(f"🚨 CLAUDE API ERROR (Check Key/Funds): {e}")
        raise

    prompt = response.content[0].text.strip()
    
    print("✅ Prompt generated successfully!")
    print("\n" + "-"*80)
    print("📝 GENERATED PROMPT:")
    print("-"*80)
    print(f"{prompt}")
    print("-"*80)
    
    return prompt

# === STEP 2: PROMPT REVIEW AND APPROVAL ===
def review_and_approve_prompt(prompt: str) -> tuple[bool, str]:
    """
    Displays the prompt and allows user to approve, edit, or regenerate.
    Returns (approved, final_prompt)
    """
    print("\n" + "="*80)
    print("🔍 STEP 2: PROMPT REVIEW AND APPROVAL")
    print("="*80)
    
    while True:
        print("\n📋 OPTIONS:")
        print("  [1] ✅ Approve and generate image")
        print("  [2] ✏️  Edit the prompt manually")
        print("  [3] 🔄 Regenerate a new prompt")
        print("  [4] ❌ Cancel")
        
        choice = input("\n👉 Enter your choice (1-4): ").strip()
        
        if choice == "1":
            print("\n✅ Prompt approved! Proceeding to image generation...")
            return True, prompt
        
        elif choice == "2":
            print("\n" + "-"*80)
            print("✏️  MANUAL EDIT MODE")
            print("-"*80)
            print("Enter your edited prompt below (press Enter twice when done):")
            print()
            lines = []
            while True:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            
            edited_prompt = "\n".join(lines[:-1]).strip()  # Remove last empty line
            if edited_prompt:
                print("\n" + "-"*80)
                print("📝 UPDATED PROMPT:")
                print("-"*80)
                print(edited_prompt)
                print("-"*80)
                return True, edited_prompt
            else:
                print("⚠️  No changes made. Returning to menu...")
                continue
        
        elif choice == "3":
            print("\n🔄 Regeneration requested. Returning to Step 1...")
            return False, prompt  # Signal to regenerate
        
        elif choice == "4":
            print("\n❌ Operation cancelled by user.")
            return None, None
        
        else:
            print("⚠️  Invalid choice. Please enter 1, 2, 3, or 4.")

# === STEP 3: IMAGE GENERATION (OpenAI DALL-E 3) ===
def generate_base_image(prompt: str) -> str:
    """Generates the image using DALL-E 3 and returns the temporary URL."""
    print("\n" + "="*80)
    print("🎨 STEP 3: GENERATING BASE IMAGE WITH DALL-E 3")
    print("="*80)
    
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found in .env file.")

    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    print("📤 Sending prompt to DALL-E 3 API...")
    print("⏳ This may take 10-30 seconds...")
    
    try:
        response = client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1,
            response_format="url"
        )

        image_url = response.data[0].url

        print("✅ Image generated successfully!")
        print(f"🔗 Temporary URL: {image_url[:60]}...")
        return image_url

    except openai.APIError as e:
        print(f"❌ OpenAI API Request Failed: {e}")
        raise

# === STEP 3B: Download and Save File ===
def download_and_save_image(image_url: str, output_dir: str) -> str:
    """Downloads the image from the temporary URL and saves it locally."""
    print("\n💾 Downloading image from temporary URL...")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    timestamp = int(time.time())
    filename = f"dalle_base_{timestamp}.png"
    full_path = os.path.join(output_dir, filename)

    try:
        image_response = requests.get(image_url, stream=True)
        image_response.raise_for_status()

        with open(full_path, 'wb') as file:
            for chunk in image_response.iter_content(chunk_size=8192):
                file.write(chunk)

        print(f"✅ Base image saved to: {full_path}")
        return full_path

    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to download image from DALL-E URL: {e}")
        return None

# === STEP 4: ADD TEXT OVERLAY WITH BOX ===
def add_text_overlay_with_pillow(input_path: str, quote: str, output_dir: str) -> str:
    """Adds semi-transparent rounded box and centered text to the image."""
    print("\n" + "="*80)
    print("✍️ STEP 4: ADDING TEXT OVERLAY WITH SEMI-TRANSPARENT BOX")
    print("="*80)

    try:
        # Open the image, making sure it supports transparency for the overlay
        base_img = Image.open(input_path).convert("RGBA")
        width, height = base_img.size
        total_image_area = width * height
        target_box_area = total_image_area * TARGET_IMAGE_COVERAGE
        
        print(f"📐 Image dimensions: {width}x{height}px")

        # 1. Load Font and Wrap Text
        print("🔤 Loading font and wrapping text...")
        font_path = find_font_path(font_name="Arial.ttf")
        try:
            font = ImageFont.truetype(font_path, FONT_SIZE)
        except IOError:
            print(f"⚠️ Font not found. Using default.")
            font = ImageFont.load_default()

        # Use textwrap for professional line breaks
        wrapped_lines = textwrap.wrap(quote.upper(), width=MAX_CHAR_WIDTH)
        print(f"📝 Text wrapped into {len(wrapped_lines)} lines")

        # Calculate text dimensions (max width and total height)
        max_line_width = 0
        line_heights = []
        
        # Use ImageDraw.Draw.textbbox() for precise sizing (Pillow 9.0.0+)
        for line in wrapped_lines:
            # textbbox returns (x0, y0, x1, y1)
            bbox = ImageDraw.Draw(base_img).textbbox((0, 0), line, font=font)
            line_w = bbox[2] - bbox[0]
            line_h = bbox[3] - bbox[1]
            max_line_width = max(max_line_width, line_w)
            line_heights.append(line_h)

        # Calculate total text block height with spacing
        avg_line_height = sum(line_heights) / len(line_heights) if line_heights else 0
        total_text_height = sum(line_heights) + (avg_line_height * LINE_SPACING * (len(wrapped_lines) - 1))

        # 2. Calculate box dimensions with padding
        print("📦 Calculating box dimensions and position...")
        text_w = max_line_width
        text_h = total_text_height
        
        box_w = text_w + (BOX_PADDING * 2)
        box_h = text_h + (BOX_PADDING * 2)
        actual_box_area = box_w * box_h

        # 3. Verify the box fits within 20% target (with some tolerance)
        coverage_percent = (actual_box_area / total_image_area) * 100
        print(f"📊 Box coverage: {coverage_percent:.1f}% of image (target: {TARGET_IMAGE_COVERAGE*100}%)")
        
        # 4. Calculate centered position
        # Center of image
        center_x = width / 2
        center_y = height / 2
        
        # Box coordinates (centered)
        x0_box = center_x - (box_w / 2)
        y0_box = center_y - (box_h / 2)
        x1_box = center_x + (box_w / 2)
        y1_box = center_y + (box_h / 2)
        
        # Text starting position (top-left of text block, centered in box)
        x_start_text = x0_box + BOX_PADDING
        y_start_text = y0_box + BOX_PADDING

        # 5. Create the Box Overlay Layer
        print("🎨 Drawing semi-transparent box...")
        # Create a temporary transparent layer for the box
        overlay = Image.new('RGBA', base_img.size, (255, 255, 255, 0))
        draw_overlay = ImageDraw.Draw(overlay)

        # Draw the semi-transparent rounded white rectangle
        fill_color = BOX_COLOR + (BOX_ALPHA,) # (R, G, B, Alpha)
        draw_overlay.rounded_rectangle(
            [x0_box, y0_box, x1_box, y1_box],
            radius=BOX_RADIUS,
            fill=fill_color
        )

        # Blend the overlay onto the base image
        base_img = Image.alpha_composite(base_img, overlay)

        # 6. Add the Text
        print("✍️ Adding text overlay...")
        # Get a new drawing context for the combined image
        draw_text = ImageDraw.Draw(base_img)

        # Draw each line of text
        current_y = y_start_text
        for i, line in enumerate(wrapped_lines):
            # Center each line horizontally within the text block
            bbox = draw_text.textbbox((0, 0), line, font=font)
            line_w = bbox[2] - bbox[0]
            line_x = center_x - (line_w / 2)

            draw_text.text(
                (line_x, current_y),
                line,
                font=font,
                fill=TEXT_COLOR,
                stroke_width=2,
                stroke_fill="black"
            )

            # Advance Y position
            if i < len(wrapped_lines) - 1:
                current_y += line_heights[i] + (avg_line_height * LINE_SPACING)

        # 7. Save Final Image
        print("💾 Saving final image...")
        final_filename = f"dalle_final_{int(time.time())}.png"
        final_path = os.path.join(output_dir, final_filename)

        # Convert back to RGB for a standard, non-transparent PNG/JPEG if desired
        base_img.convert("RGB").save(final_path)

        # Clean up the base image
        print("🧹 Cleaning up temporary base image...")
        os.remove(input_path)
        
        print("✅ Text overlay complete!")

        return final_path

    except Exception as e:
        print(f"❌ Text overlay failed: {e}")
        return None

# === MAIN EXECUTION ===
if __name__ == "__main__":
    base_image_path = None
    
    print("\n" + "="*80)
    print("🚀 IMAGE GENERATION PIPELINE STARTED")
    print("="*80)
    print(f"📁 Output folder: {OUTPUT_FOLDER}")
    print(f"💬 Quote: {QUOTE[:50]}...")
    print("="*80)
    
    try:
        if not all([ANTHROPIC_API_KEY, OPENAI_API_KEY]):
            raise ValueError("ANTHROPIC_API_KEY or OPENAI_API_KEY is missing from your .env file.")

        # Step 1 & 2: Claude generates and user reviews the prompt (with possible regeneration loop)
        approved = False
        final_prompt = None
        
        while not approved:
            # STEP 1: Generate prompt
            image_prompt = get_image_prompt_from_llm(BRAND_DESCRIPTION, QUOTE)
            
            # STEP 2: Review and approve prompt
            approval_result, final_prompt = review_and_approve_prompt(image_prompt)
            
            if approval_result is None:
                # User cancelled
                print("\n👋 Exiting pipeline...")
                exit(0)
            elif approval_result:
                # User approved (either original or edited)
                approved = True
            # If approval_result is False, loop continues to regenerate

        # STEP 3: DALL-E 3 generates the image and returns the temporary URL
        image_url = generate_base_image(final_prompt)

        if image_url:
            # STEP 3B: Download and save the base image locally
            base_image_path = download_and_save_image(image_url, OUTPUT_FOLDER)

            if base_image_path:
                # STEP 4: Add the quote overlay and save the final image
                final_path = add_text_overlay_with_pillow(base_image_path, QUOTE, OUTPUT_FOLDER)

                if final_path:
                    print("\n" + "="*80)
                    print("✨ FINAL IMAGE COMPLETE!")
                    print("="*80)
                    print(f"📁 File saved to: {final_path}")
                    print("="*80)
                else:
                    print(f"\n❌ Overlay failed. Base image remains at: {base_image_path}")

    except ValueError as e:
        print(f"\n🚨 CONFIGURATION ERROR: {e}")
    except Exception as e:
        print(f"\n🚨 UNEXPECTED ERROR: {e}")
