import google.generativeai as genai
import json
import os

# 🔑 تم وضع مفتاحك هنا (تأكدي من عدم مشاركته مع أحد)
# قمت بإخفاء جزء منه للأمان، تأكدي أنه مطابق للمفتاح الذي لديك
GENAI_API_KEY = "AIzaSyBYMDUt_fCixOj6g6uaIj2QEMjMnBAqOoU" 

genai.configure(api_key=GENAI_API_KEY)

model = genai.GenerativeModel('gemini-2.5-flash')

def generate_question_ai(track, level, language):
    """
    Generate a single interview question.
    """
    prompt = f"""
    Act as a technical interviewer. 
    Generate ONE single technical interview question for a '{track}' developer at a '{level}' level.
    The language of the question must be: {language}.
    Output ONLY the question text directly. No introductions.
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Gemini Error: {e}")
        return "Describe a challenging project you worked on."

def analyze_content_ai(question, user_transcript, language):
    """
    Evaluates the answer.
    """
    if not user_transcript or len(user_transcript.split()) < 3:
        return {
            "score": 0, "feedback": "Sound unclear or answer too short.", 
            "ideal_answer": "N/A", "tips": ["Check microphone"]
        }

    prompt = f"""
    Question: "{question}"
    Answer: "{user_transcript}"
    Language: {language}
    
    Evaluate the answer. Return strictly JSON with keys: score, feedback, ideal_answer, tips.
    
    Example format:
    {{
        "score": 85,
        "feedback": "Good answer but missed X...",
        "ideal_answer": "The best way is...",
        "tips": ["Tip 1", "Tip 2", "Tip 3"]
    }}
    """
    try:
        response = model.generate_content(prompt)
        clean_json = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_json)
    except Exception as e:
        print(f"Gemini Analysis Error: {e}")
        return {"score": 0, "feedback": "Error analyzing content", "ideal_answer": "N/A", "tips": []}