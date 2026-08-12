import os
import json
import io
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pypdf
from google import genai
from google.genai import types

app = FastAPI()

# Allow your frontend layout to communicate with this backend cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# YOUR GEMINI API KEY ASSIGNMENT
# =====================================================================
API_KEY_STRING = "AQ.Ab8RN6KG1sCCwzHCHHcSEalxjHY6Q-e0Ga1TuWmh-xyKUuXdyQ"
client = genai.Client(api_key=API_KEY_STRING)


def extract_text_from_pdf(file_stream) -> str:
    """Parses text out of an uploaded PDF file object"""
    try:
        reader = pypdf.PdfReader(file_stream)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text.strip()
    except Exception as e:
        print(f"PDF Extraction Error: {e}")
        return ""


# 🎯 ROUTE 1: ANALYZE AND SCORE AN UPLOADED CV
@app.post("/analyze-cv")
async def analyze_cv(
    cv_file: UploadFile = File(...),
    job_description: str = Form(...)
):
    # 1. Read the uploaded file into memory and extract text
    file_content = await cv_file.read()
    pdf_stream = io.BytesIO(file_content)
    cv_text = extract_text_from_pdf(pdf_stream)
    
    if not cv_text:
        return {"overall_score": 0, "matched_skills": [], "missing_keywords": ["Could not parse PDF text"], "actionable_improvements": []}

    # 2. Construct the prompt for the AI
    prompt = f"""
    You are an expert HR manager and ATS optimization system. 
    Analyze this candidate's CV text against the target Job Description.
    
    Target Job Description:
    {job_description}
    
    Candidate CV Text:
    {cv_text}
    """
    
    # 3. Call the API requesting a clean JSON structure back
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "overall_score": types.Schema(type=types.Type.INTEGER, description="Score from 0 to 100"),
                    "matched_skills": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "missing_keywords": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "formatting_feedback": types.Schema(type=types.Type.STRING),
                    "actionable_improvements": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING))
                },
                required=["overall_score", "matched_skills", "missing_keywords", "actionable_improvements"]
            )
        )
    )
    
    return json.loads(response.text)


# 🎯 ROUTE 2: GENERATE A BRAND NEW TAILORED CV
@app.post("/generate-cv")
async def generate_cv(
    job_title: str = Form(...),
    experience: str = Form(...)
):
    prompt = f"""
    You are an expert CV writer. Create a highly professional, ATS-optimized CV based on the user's details.
    Make it punchy, impact-driven, and highlight technical strengths.

    Target Job Title: {job_title}
    User Background & Experience: {experience}

    Format the output strictly using clean Markdown headers and clear bullet points.
    """

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )

    return {"status": "success", "cv_markdown": response.text}


if __name__ == "__main__":
    import uvicorn
    print("Launching Python Backend on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)