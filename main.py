from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import schemas
import image_analyzer
import text_generator

app = FastAPI(
    title="ArtSense AI Microservice",
    description="Сервіс для розпізнавання стилів картин та генерації описів."
)

# Налаштування CORS для взаємодії з React-сайтом
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # В продакшені вкажіть домен вашого сайту, наприклад: ["https://your-art-site.vercel.app"]
    allow_credentials=True,
    allow_methods=["POST"],
    allow_headers=["*"],
)

# --- ЕНДПОІНТ 1: Розпізнавання стилю ---
@app.post("/suggest-styles", response_model=schemas.StyleSuggestionResponse)
async def suggest_styles_for_artwork(file: UploadFile = File(...)):
    """
    Приймає зображення, аналізує його та повертає список запропонованих стилів.
    """
    image_bytes = await file.read()
    try:
        suggestions = image_analyzer.predict_styles(image_bytes)
        return {"suggestions": suggestions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка аналізу зображення: {e}")

# --- ЕНДПОІНТ 2: Створення опису ---
@app.post("/create-description", response_model=schemas.DescriptionResponse)
async def create_artwork_description(request: schemas.DescriptionRequest):
    """
    Приймає підтверджені стилі, генерує опис картини.
    """
    try:
        ai_description = text_generator.generate_description(
            styles=request.accepted_styles,
            artist_name=request.artist_name,
            artwork_title=request.artwork_title
        )
        return {
            "artwork_id": request.artwork_id,
            "ai_generated_description": ai_description
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка генерації опису: {e}")