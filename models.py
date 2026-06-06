from sqlalchemy import Column, Integer, String, DateTime
from database import Base
from datetime import datetime

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    age = Column(Integer)
    email = Column(String, unique=True, index=True)
    password = Column(String)


class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, index=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    risk = Column(String)
    final_risk = Column(String)      # 🔥 NEW
    final_score = Column(Integer)    # 🔥 NEW

    score = Column(Integer)
    control_score = Column(Integer)
    asi = Column(Integer)
    bds = Column(Integer)
    reliability = Column(Integer)
    user_type = Column(String)