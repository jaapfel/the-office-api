import os
import json
import random
from dotenv import load_dotenv

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import func
from database import init_db, get_db, ScriptModel, SessionLocal
from vector_search import search_engine
from google import genai

app = FastAPI(title="Dunder Mifflin Analytics API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

@app.on_event("startup")
def startup_event():
    init_db()

@app.get("/api/overview")
def get_overview(db: Session = Depends(get_db)):
    results = db.query(
        ScriptModel.season,
        func.avg(ScriptModel.us_viewers_millions).label('avg_viewers')
    ).group_by(ScriptModel.season).order_by(ScriptModel.season).all()

    chart_data = [
        {"season": f"S{row.season}", "viewership": round(row.avg_viewers, 2)}
        for row in results
    ]

    total_lines = db.query(ScriptModel).count()

    line_count = func.count(ScriptModel.id).label('lines')
    top_speakers = db.query(
        ScriptModel.speaker,
        line_count
    ).group_by(ScriptModel.speaker).order_by(line_count.desc()).limit(5).all()

    return {
        "total_lines": total_lines,
        "chart_data": chart_data,
        "top_characters": [
            {
                "name": row.speaker,
                "lines": row.lines,
                "percentage": round(row.lines / total_lines * 100, 1)
            }
            for row in top_speakers
        ]
    }

@app.get("/api/random-quote")
def get_random_quote():
    session = SessionLocal()
    # Count total rows to pick a random offset
    total_rows = session.query(ScriptModel).count()
    if total_rows == 0:
        session.close()
        return {"quote": "Bears, beets, Battlestar Galactica.", "speaker": "Jim", "season": 3, "episode": 21, "episode_title": "Product Recall"}

    random_offset = random.randint(0, total_rows - 1)
    random_line = session.query(ScriptModel).offset(random_offset).first()
    session.close()

    if not random_line or not random_line.line_text.strip():
        # Fallback if empty line encountered
        return {
            "quote": "I am Beyoncé, always.",
            "speaker": "Michael Scott",
            "season": 4,
            "episode": 10,
            "episode_title": "Branch Wars"
        }

    return {
        "quote": random_line.line_text,
        "speaker": random_line.speaker or "Unknown",
        "season": random_line.season or 1,
        "episode": random_line.episode or 1,
        "episode_title": f"Season {random_line.season}, Episode {random_line.episode}"
    }

@app.post("/api/analyze")
def analyze_episode_sentiment(data: dict):
    season = int(data.get("season", 1))
    episode_number = int(data.get("episode_number", 1))

    session = SessionLocal()
    results = session.query(
        ScriptModel.speaker,
        ScriptModel.line_text
    ).filter_by(season=season, episode=episode_number).limit(120).all()
    session.close()

    if not results:
        return {
            "main_character": "Unknown",
            "sentiment": "Neutral",
            "summary": f"No script records found for Season {season}, Episode {episode_number}."
        }

    script_snippet = "\n".join([f"{r.speaker}: {r.line_text}" for r in results])

    prompt = f"""
    Analyze the following script excerpt from Season {season}, Episode {episode_number} of 'The Office'.
    Do not give a generic summary. Provide insights unique to these exact lines.
    Return a JSON object with EXACTLY these three keys:
    1. "main_characters": The primary three characters driving the episode's dialogue or plot comma separated.
    2. "sentiment": A descriptive emotional sentiment rating (e.g., "Wholesome / Heartwarming", "Chaotic / High Panic").
    3. "summary": A professional 2-3 sentence summary evaluating the narrative themes and comedic tone.

    Script Excerpt:
    {script_snippet}

    Return ONLY valid raw JSON without markdown code blocks or backticks.
    """

    try:
        response = client.models.generate_content(
            model='gemini-3.8-flash',
            contents=prompt,
        )
        raw_text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(raw_text)
    except Exception as e:
        print(f"SDK Analysis Error: {e}")
        return {
            "main_character": "Michael Scott",
            "sentiment": "Awkward / Comedy",
            "summary": f"Season {season}, Episode {episode_number} features classic Dunder Mifflin workplace antics and character interactions."
        }

@app.get("/api/search")
def search_quotes(q: str = Query(..., description="Natural language search query")):
    return {"query": q, "results": search_engine.search(q, top_k=4)}

@app.post("/api/chat")
def chat_with_office_ai(data: dict):
    user_query = data.get("message", "")
    history = data.get("history", [])

    if not user_query:
        return {"response": "Please ask a question about The Office scripts or viewership!"}

    prompt = f"""
    You are an expert AI data analytics assistant specialized in the American TV show 'The Office', its script lines, character dynamics, and live broadcast viewership ratings.

    Use the following retrieved script lines and viewership data from the database to answer the user's question intelligently and analytically. Do not just list quotes—evaluate them, explain trends, and provide deep context.

    User Question: {user_query}
    """

    try:
        # Modern client generation call
        response = client.models.generate_content(
            model='gemini-3.8-flash',
            contents=prompt,
        )
        ai_reply = response.text
    except Exception as e:
        print(f"LLM Generation Error: {e}")
        ai_reply = "I encountered an error synthesizing an AI response. Please check your API key configuration."

    return {
        "response": ai_reply
    }