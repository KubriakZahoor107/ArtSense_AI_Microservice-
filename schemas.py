from pydantic import BaseModel, Field
from typing import List

class StyleSuggestion(BaseModel):
    style: str
    confidence: float = Field(..., ge=0, le=100)

class StyleSuggestionResponse(BaseModel):
    suggestions: List[StyleSuggestion]

class DescriptionRequest(BaseModel):
    artwork_id: int
    artist_name: str
    artwork_title: str
    accepted_styles: List[str] = Field(..., min_length=1)

class DescriptionResponse(BaseModel):
    artwork_id: int
    ai_generated_description: str