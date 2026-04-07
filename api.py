import io
import time
import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ai_logic import analyze_leaf
from nlp_logic import generate_treatment_plan, pre_scan_image

# 1. Create the App FIRST
app = FastAPI(title="AI Crop Doctor API")

# 2. Setup Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Define the Front Door (The Home Page)
@app.get("/")
async def read_index():
    return FileResponse('index.html')

# 4. Define the AI Logic
@app.post("/api/analyze")
def analyze_crop(
    image: UploadFile = File(...),
    language: str = Form("English"),
    question: str = Form("")
):
    try:
        # Read the image safely into memory
        image_bytes = image.file.read()
        
        # Give a copy to the Universal Pre-Scanner (Gemini)
        scan_result = pre_scan_image(io.BytesIO(image_bytes))
        
        # Prevent the "High Traffic" 429 error
        time.sleep(2)

        # The Routing Logic (Dual-Brain Architecture)
        if "NOT_PLANT" in scan_result:
            return {"status": "error", "message": "Nice try! That doesn't look like a plant or a leaf."}

        if "GENERIC_HEALTHY" in scan_result:
            disease_result = "healthy crop"
        else:
            disease_result = analyze_leaf(io.BytesIO(image_bytes)) 
        
        if "ERROR" in disease_result:
            return {
                "status": "success",
                "diagnosis": disease_result,
                "treatment": "No treatment needed. Please upload a clear image of a plant leaf."
            }

        # Run Gemini Treatment Plan 
        treatment_plan = generate_treatment_plan(
            disease_result, 
            user_text=question, 
            selected_lang=language, 
            audio_path=None 
        )
        
        return {
            "status": "success",
            "diagnosis": disease_result,
            "treatment": treatment_plan
        }
        
    except Exception as e:
        print(f"CRASH ERROR: {str(e)}")
        return {"status": "error", "message": f"Backend Error: {str(e)}"}