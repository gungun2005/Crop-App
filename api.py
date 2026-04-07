import io
import time
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from ai_logic import analyze_leaf
from nlp_logic import generate_treatment_plan, pre_scan_image
from fastapi.responses import FileResponse

@app.get("/")
async def read_index():
    return FileResponse('index.html')

app = FastAPI(title="AI Crop Doctor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/analyze")
def analyze_crop(  # <-- 'async' removed to prevent AI deadlocks!
    image: UploadFile = File(...),
    language: str = Form("English"),
    question: str = Form("")
):
    try:
        # 1. Read the image safely into memory ONCE
        image_bytes = image.file.read()
        
        # 2. Give a copy to the Universal Pre-Scanner (Gemini)
        scan_result = pre_scan_image(io.BytesIO(image_bytes))
        
        # This prevents the "High Traffic" 429 error!
        time.sleep(2)

        # 3. The Routing Logic (Dual-Brain Architecture)
        if "NOT_PLANT" in scan_result:
            return {"status": "error", "message": "Nice try! That doesn't look like a plant or a leaf."}

        if "GENERIC_HEALTHY" in scan_result:
            # Skip the CNN completely. We already know it's a healthy plant.
            disease_result = "healthy crop"
        else:
            # It's diseased! Give a fresh copy to the CNN to diagnose exactly what it is.
            disease_result = analyze_leaf(io.BytesIO(image_bytes)) 
        
        # --- THE STOP SIGN FIX ---
        if "ERROR" in disease_result:
            return {
                "status": "success",
                "diagnosis": disease_result,
                "treatment": "No treatment needed. Please upload a clear image of a plant leaf."
            }

        # 4. Run Gemini Treatment Plan 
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
        # If it crashes, print the EXACT error to your terminal so we can see it!
        print(f"CRASH ERROR: {str(e)}") 
        return {"status": "error", "message": f"Backend Error: {str(e)}"}