import ollama
import os
import base64

# ===============================================================
# CORE GRADING FUNCTION
# ===============================================================
def ai_grader(image_path, question, model_answer):
    """
    Uses LLaVA (via Ollama) to grade a student's handwritten answer sheet.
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
# MAIN PROGRAM
# ===============================================================
def main():
    print("="*60)
    print("🤖 AI PAPER ANSWER GRADER (LLaVA + Ollama)")
    print("="*60)

    # CONFIGURE HERE
    image_path = "student_answer.jpg"   # your photo of handwritten answer
    question = "What is Pythagoras theorem?"
    model_answer = "The square of the hypotenuse of a right triangle is equal to the sum of the squares of the other two sides."

    print(f"[+] Question: {question}")
    print("[+] Evaluating answer sheet... please wait.\n")

    result = ai_grader(image_path, question, model_answer)

    print("="*60)
    print("📝 RESULT")
    print("="*60)
    print(result)
    print("="*60)

if __name__ == "__main__":
    main()
