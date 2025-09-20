import ollama
import os
import base64
from pdf2image import convert_from_path

# ===============================================================
# CORE GRADING FUNCTION
# ===============================================================
def ai_grader(image_path, question, model_answer):
    """
    Uses LLaVA (via Ollama) to grade a student's handwritten answer sheet image.
    """
    if not os.path.exists(image_path):
        return f"[!] Error: File '{image_path}' not found."

    # Read image as base64
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    # Structured grading prompt
    prompt = f"""
    <image>
    **ROLE:** You are an expert and fair exam evaluator.

    **QUESTION:** {question}

    **IDEAL ANSWER:** {model_answer}

    **TASK:**
    1. TRANSCRIBE the handwritten student answer.
    2. COMPARE it with the ideal answer (focus on meaning, not grammar).
    3. SCORE it between 0–100%.
    4. GIVE constructive FEEDBACK.
    5. LIST missing KEYWORDS if any.

    **OUTPUT FORMAT (strict JSON):**
    {{
      "Transcript": "...",
      "Score": "...%",
      "Missing_Keywords": ["..."],
      "Feedback": "..."
    }}
    """

    try:
        response = ollama.chat(
            model="llava",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64]
                }
            ]
        )
        return response["message"]["content"]

    except Exception as e:
        return f"[!] AI Error: {e}"

# ===============================================================
# PDF HANDLER
# ===============================================================
def pdf_to_images(pdf_path, output_folder="pdf_pages"):
    """
    Converts PDF pages into images (JPEG).
    Returns a list of saved image file paths.
    """
    if not os.path.exists(pdf_path):
        print(f"[!] Error: PDF '{pdf_path}' not found.")
        return []

    os.makedirs(output_folder, exist_ok=True)

    print(f"[~] Converting PDF '{pdf_path}' into images...")
    pages = convert_from_path(pdf_path, dpi=200)

    image_paths = []
    for i, page in enumerate(pages):
        img_path = os.path.join(output_folder, f"page_{i+1}.jpg")
        page.save(img_path, "JPEG")
        image_paths.append(img_path)

    return image_paths

# ===============================================================
# MAIN PROGRAM
# ===============================================================
def main():
    print("="*60)
    print("🤖 AI PAPER ANSWER GRADER (LLaVA + Ollama, PDF Support)")
    print("="*60)

    # CONFIGURE HERE
    pdf_path = "student_answer.pdf"   # <-- your PDF file
    question = "What is Pythagoras theorem?"
    model_answer = "The square of the hypotenuse of a right triangle is equal to the sum of the squares of the other two sides."

    # Convert PDF to images
    image_paths = pdf_to_images(pdf_path)

    if not image_paths:
        print("[!] No images extracted. Exiting.")
        return

    all_results = []
    for img_path in image_paths:
        print(f"\n[+] Evaluating page: {img_path}")
        result = ai_grader(img_path, question, model_answer)
        all_results.append({ "page": img_path, "result": result })

    # Final Output
    print("\n" + "="*60)
    print("📝 FINAL RESULT")
    print("="*60)
    for r in all_results:
        print(f"\n📄 Page: {r['page']}\n{r['result']}")
    print("="*60)

if __name__ == "__main__":
    main()
