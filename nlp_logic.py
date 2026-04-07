import os
import google.generativeai as genai
from PIL import Image

# Gemini API key
genai.configure(api_key="AIzaSyAQ_62dewIrXX7or5rGarx7bygZ9U8qUw8")

MODEL_NAME = 'gemini-2.0-flash'

def pre_scan_image(image_stream):
    """
    Acts as a universal pre-scanner. Detects if it's a plant, 
    and checks if it is universally healthy before bothering the CNN.
    """
    try:
        img = Image.open(image_stream)
        model = genai.GenerativeModel(MODEL_NAME)
        prompt = (
            "Analyze this image. "
            "1. If it is NOT a plant, leaf, or crop, reply exactly with 'NOT_PLANT'. "
            "2. If it IS a plant, and it looks completely green and healthy with no visible signs of disease, reply exactly with 'GENERIC_HEALTHY'. "
            "3. If it IS a plant, but it shows signs of spots, wilting, yellowing, or disease, reply exactly with 'DISEASED'. "
            "Reply with ONLY one of those three words."
        )
        
        response = model.generate_content([img, prompt])
        result = response.text.strip().upper()
        return result
        
    except Exception as e:
        print(f"Pre-Scan Error: {e}")
        # Fail-open: If the API fails, assume it's a diseased plant so the CNN can try.
        return "DISEASED"

def generate_treatment_plan(disease_result, user_text="", selected_lang="English", audio_path=None):
    """
    Takes the CNN diagnosis and generates a localized, readable treatment plan or maintenance guide.
    """
    # 🚨 THE EXPERT FALLBACK 🚨
    if disease_result == "UNKNOWN_DISEASE":
        return (
            "**Diagnosis Result: Inconclusive**\n\n"
            "This image contains a condition that is currently outside my primary training database. "
            "I am trained specifically on the most common diseases for Tomato, Potato, and Bell Pepper crops.\n\n"
            "Because I cannot identify this with high confidence, I recommend consulting a local agricultural expert, "
            "botanist, or your nearest university extension office for a precise physical diagnosis."
        )

    # 1. THE HEALTHY VS. DISEASED LOGIC SPLIT
    is_healthy = "healthy" in disease_result.lower()
    
    # 2. THE BULLETPROOF PROMPT (Bypassing the outdated SDK)
    if is_healthy:
        prompt = (
            f"You are a native {selected_lang} speaking agricultural expert. "
            f"The CNN model detected: {disease_result}. "
            f"Provide actionable maintenance steps to keep this crop healthy. "
            f"Use standard numbers (1., 2.) and empty lines for spacing. No markdown.\n\n"
            f"*** CRITICAL OVERRIDE ***\n"
            f"You MUST translate your ENTIRE response into {selected_lang}. "
            f"If {selected_lang} is not English, you are strictly forbidden from outputting English words."
        )
    else:
        prompt = (
            f"You are a native {selected_lang} speaking agricultural expert. "
            f"The CNN model detected the disease: {disease_result}. "
            f"Provide a specific, step-by-step treatment plan to cure this disease. "
            f"Use standard numbers (1., 2.) and empty lines for spacing. No markdown.\n\n"
            f"*** CRITICAL OVERRIDE ***\n"
            f"You MUST translate your ENTIRE response into {selected_lang}. "
            f"If {selected_lang} is not English, you are strictly forbidden from outputting English words."
        )

    # 3. Append optional user context
    if user_text:
        prompt += f"\n\nUser Question: {user_text}"

    # --- DEBUGGING PRINT ---
    print(f"\n[DEBUG] Backend received Language: '{selected_lang}' | Disease: '{disease_result}'")

    try:
        # 4. Standard API Call (Works on all SDK versions)
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        error_message = str(e).lower()
        
        # 🚨 DEBUG: This prints the real error to your terminal so we can see it
        print(f"\n[GEMINI API ERROR]: {e}\n")
        
        # 5. The "Presentation Saver" Offline Fallback
        if "429" in error_message or "exhausted" in error_message or "quota" in error_message:
            fallback_disease = disease_result.replace("_", " ").replace(":", "")
            
            # If the CNN says it's healthy, give offline healthy advice
            if is_healthy:
                return (
                    f"**Standard Maintenance Plan:**\n\n"
                    f"1. **Watering:** Continue your current schedule to maintain consistent soil moisture. Water at the base of the plant.\n\n"
                    f"2. **Sunlight:** Ensure the crop continues to receive 6-8 hours of adequate sunlight.\n\n"
                    f"3. **Monitoring:** Check leaves weekly for any early signs of pests, spots, or discoloration."
                )
            
            # If the CNN says it's diseased, give offline treatment advice
            else:
                return (
                    f"**Emergency Treatment Plan:**\n\n"
                    f"1. **Isolation:** Immediately remove and destroy any severely affected leaves to prevent the disease from spreading to healthy crops.\n\n"
                    f"2. **Environment:** Ensure proper soil drainage and avoid overhead watering to keep the foliage dry.\n\n"
                    f"3. **Treatment:** Apply a standard, crop-appropriate organic fungicide or neem oil spray. Apply during the early morning or late evening.\n\n"
                    f"*(Note: Advanced cloud diagnostics are currently running in offline mode. Standard agricultural safety practices apply.)*"
                )
                
        return f"System Error generating treatment plan: {str(e)}"