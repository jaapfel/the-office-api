import os
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, Float, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DB_FILE = "sqlite:///the_office.db"
engine = create_engine(DB_FILE, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class ScriptModel(Base):
    __tablename__ = "scripts"
    id = Column(Integer, primary_key=True, index=True)
    season = Column(Integer, index=True)
    episode = Column(Integer, index=True)
    scene = Column(Integer)
    speaker = Column(String, index=True)
    line_text = Column(Text)
    us_viewers_millions = Column(Float)
    word_count = Column(Integer)
    mood = Column(String, index=True)

def init_db():
    # 1. Force creation of tables immediately
    Base.metadata.create_all(bind=engine)

    session = SessionLocal()
    count = session.query(ScriptModel).count()
    print(f"Database check: Found {count} rows in 'scripts' table.")

    if count == 0:
        csv_path = "scripts.csv"
        if os.path.exists(csv_path):
            print(f"Seeding database from {csv_path} (this may take a moment)...")
            df = pd.read_csv(csv_path)
            scripts_to_add = [
                ScriptModel(
                    season=int(row['season']),
                    episode=int(row['episode']),
                    scene=int(row.get('scene', 1)),
                    speaker=str(row.get('speaker', 'Unknown')),
                    line_text=str(row.get('line_text', '')),
                    us_viewers_millions=float(row.get('us_viewers_millions', 7.5)),
                    word_count=int(row.get('word_count', 0)),
                    mood=str(row.get('mood', 'Awkward'))
                )
                for _, row in df.iterrows()
            ]
            session.bulk_save_objects(scripts_to_add)
            session.commit()
            print(f"Successfully seeded {len(scripts_to_add)} rows into SQLite!")
        else:
            print(f"WARNING: {csv_path} not found in project directory.")

    session.close()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()