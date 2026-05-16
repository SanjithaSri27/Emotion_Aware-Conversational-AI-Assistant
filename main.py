from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import io
import uuid
import sys
import numpy as np
import librosa

sys.path.insert(0, "src")
from model import EmotionCNNLSTM
from response_gen import EmotionResponseGenerator

app = FastAPI(title="Emotion AI API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load emotion model
device = torch.device("cpu")
emotion_model = EmotionCNNLSTM()
emotion_model.load_state_dict(
    torch.load("models/emotion_model.pt", map_location=device)
)
emotion_model.eval()

# Load response generator
response_gen = EmotionResponseGenerator()

class TextRequest(BaseModel):
    text: str
    session_id: str = ""

class AnalysisResponse(BaseModel):
    emotion: str
    confidence: float
    response: str
    session_id: str

@app.post("/analyze/audio", response_model=AnalysisResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    session_id: str = Form("")
):
    # Read audio bytes
    audio_bytes = await file.read()
    
    # Save to temp file and load
    temp_path = "temp_audio.wav"
    with open(temp_path, "wb") as f:
        f.write(audio_bytes)
    
    # Load with librosa
    y, sr = librosa.load(temp_path, sr=22050)
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    
    # Pad or truncate
    max_len = 128
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))
    else:
        mfcc = mfcc[:, :max_len]
    
    # Run emotion model
    session_id = session_id or str(uuid.uuid4())
    tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)
    
    with torch.no_grad():
        logits, _ = emotion_model(tensor)
        probs = torch.softmax(logits, dim=1)
        emotion_id = probs.argmax().item()
        confidence = probs.max().item()
    
    # Generate response
    response, emotion = response_gen.generate(
        "(audio input)", emotion_id, session_id
    )
    
    return AnalysisResponse(
        emotion=emotion,
        confidence=round(confidence, 4),
        response=response,
        session_id=session_id
    )

@app.post("/analyze/text", response_model=AnalysisResponse)
async def analyze_text(req: TextRequest):
    session_id = req.session_id or str(uuid.uuid4())
    # Now detects emotion from text!
    emotion_id = response_gen.detect_text_emotion(req.text)
    response, emotion = response_gen.generate(
        req.text, emotion_id, session_id
    )
    return AnalysisResponse(
        emotion=emotion,
        confidence=1.0,
        response=response,
        session_id=session_id
    )