import chromadb
from transformers import pipeline
import uuid

EMOTION_LABELS = [
    "neutral", "calm", "happy", "sad",
    "angry", "fearful", "disgusted", "surprised"
]

EMOTION_PROMPTS = {
    "happy":     "The user is feeling happy. Respond with warmth and positivity.",
    "sad":       "The user seems sad. Respond with empathy and gentle support.",
    "angry":     "The user sounds angry. Stay calm and acknowledge their feelings.",
    "fearful":   "The user appears anxious. Be reassuring and clear.",
    "disgusted": "The user is disgusted. Acknowledge their reaction.",
    "surprised": "The user seems surprised. Engage with curiosity.",
    "neutral":   "The user appears calm. Respond naturally and helpfully.",
    "calm":      "The user is calm. Maintain a friendly tone.",
}

# Text emotion mapping from classifier
TEXT_EMOTION_MAP = {
    "joy":      2,  # happy
    "sadness":  3,  # sad
    "anger":    4,  # angry
    "fear":     5,  # fearful
    "disgust":  6,  # disgusted
    "surprise": 7,  # surprised
    "neutral":  0,  # neutral
}

class EmotionResponseGenerator:
    def __init__(self, model_name="distilgpt2"):
        # LLM for response generation
        self.llm = pipeline(
            "text-generation",
            model=model_name,
            do_sample=True,
            temperature=0.7,
            repetition_penalty=1.3
        )
        
        # Text emotion classifier
        self.text_emotion = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            return_all_scores=False
        )
        
        # Vector memory
        self.chroma = chromadb.Client()
        self.memory = self.chroma.get_or_create_collection("conversation_memory")

    def detect_text_emotion(self, text: str) -> int:
        result = self.text_emotion(text)[0]
        label = result["label"].lower()
        return TEXT_EMOTION_MAP.get(label, 0)

    def store_turn(self, user_msg: str, emotion: str, response: str, session_id: str):
        self.memory.add(
            documents=[f"[{emotion.upper()}] User: {user_msg} | Bot: {response}"],
            metadatas=[{"session": session_id, "emotion": emotion}],
            ids=[str(uuid.uuid4())]
        )

    def retrieve_context(self, query: str, session_id: str, n=3) -> str:
        results = self.memory.query(
            query_texts=[query], n_results=n,
            where={"session": session_id}
        )
        if results["documents"]:
            return "\n".join(results["documents"][0])
        return ""

    def generate(self, user_input: str, emotion_id: int, session_id: str):
        emotion = EMOTION_LABELS[emotion_id]
        tone_guide = EMOTION_PROMPTS.get(emotion, EMOTION_PROMPTS["neutral"])
        context = self.retrieve_context(user_input, session_id)

        prompt = (
            f"[INSTRUCTION] {tone_guide}\n"
            f"[CONTEXT]\n{context}\n"
            f"[USER - {emotion.upper()}]: {user_input}\n"
            f"[ASSISTANT]:"
        )

        output = self.llm(prompt, max_new_tokens=80)[0]["generated_text"]
        response = output.split("[ASSISTANT]:")[-1].strip()

        self.store_turn(user_input, emotion, response, session_id)
        return response, emotion