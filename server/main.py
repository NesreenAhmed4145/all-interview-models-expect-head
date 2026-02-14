from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
import asyncio

# --- استيراد الموديولات ---
from face_server import analyze_face_emotions
from body_hand_server import analyze_body_hand
from attire_server import analyze_attire
from eye_contact import analyze_eye_contact
from gemini_service import generate_question_ai, analyze_content_ai

# 🔥🔥 استيراد ملف Verbal الجديد
from Verbal import analyze_audio_features 

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def save_temp_file(file: UploadFile):
    unique_filename = f"temp_{uuid.uuid4()}.mp4"
    with open(unique_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return unique_filename

# --- Endpoints ---

@app.post("/analyze/face")
async def api_face(file: UploadFile = File(...)):
    path = save_temp_file(file)
    try: return await asyncio.to_thread(analyze_face_emotions, path)
    finally:
        if os.path.exists(path): os.remove(path)

@app.post("/analyze/body")
async def api_body(file: UploadFile = File(...)):
    path = save_temp_file(file)
    try: return await asyncio.to_thread(analyze_body_hand, path)
    finally:
        if os.path.exists(path): os.remove(path)

@app.post("/analyze/attire")
async def api_attire(file: UploadFile = File(...)):
    path = save_temp_file(file)
    try: return await asyncio.to_thread(analyze_attire, path)
    finally:
        if os.path.exists(path): os.remove(path)

@app.post("/analyze/eye")
async def api_eye(file: UploadFile = File(...)):
    path = save_temp_file(file)
    try: return await asyncio.to_thread(analyze_eye_contact, path)
    finally:
        if os.path.exists(path): os.remove(path)

@app.post("/generate-question")
async def api_gen_question(track: str = Form(...), level: str = Form(...), language: str = Form(...)):
    return {"question": generate_question_ai(track, level, language)}

# 🔥🔥 التحديث الكبير هنا في api_content
@app.post("/analyze/content")
async def api_content(file: UploadFile = File(...), question: str = Form(...), language: str = Form(...)):
    path = save_temp_file(file)
    
    try:
        # 1. استدعاء Verbal.py للحصول على (WPM, Tone, Transcript)
        # نستخدم asyncio.to_thread لأن تحليل الصوت ثقيل
        speech_results = await asyncio.to_thread(analyze_audio_features, path, language)
        
        # 2. استخدام النص المستخرج لإرساله لـ Gemini
        transcript = speech_results.get("transcript", "")
        
        if transcript:
            analysis = analyze_content_ai(question, transcript, language)
        else:
            analysis = {
                "score": 0,
                "feedback": "No speech detected.",
                "tips": ["Speak louder"],
                "ideal_answer": "N/A"
            }
        
        # 3. إرجاع كل البيانات مع بعض
        return {
            "transcript": transcript,
            "speech_analysis": speech_results,  # ✅ هذا هو المفتاح المفقود!
            "analysis": analysis
        }

    except Exception as e:
        print(f"❌ Error: {e}")
        return {"transcript": "", "speech_analysis": None, "analysis": None}

    finally:
        if os.path.exists(path):
            try: os.remove(path)
            except: pass

if __name__ == "__main__":
    import uvicorn
    print("🚀 Server Running on Port 5000")
    uvicorn.run(app, host="0.0.0.0", port=5000)