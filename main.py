from fastapi import FastAPI
from pydantic import BaseModel
import random
import smtplib
import pandas as pd
import numpy as np
import json
from catboost import CatBoostClassifier
from datetime import datetime
from database import engine, Base, SessionLocal
from models import User, Assessment
import pytz

# ---------------- INIT ----------------
app = FastAPI()
Base.metadata.create_all(bind=engine)

otp_store = {}

# ---------------- LOAD MODEL ----------------
model = CatBoostClassifier()
model.load_model("risk_model.cbm")

with open("digiaddix_freeze_config.json") as f:
    config = json.load(f)

feature_columns = config["feature_columns"]
control_cols = config["control_impact_columns"]

# ---------------- SCHEMAS ----------------
class SignupModel(BaseModel):
    name: str
    age: int
    email: str
    password: str

class LoginModel(BaseModel):
    email: str
    password: str

class ForgotModel(BaseModel):
    email: str

class VerifyOtpModel(BaseModel):
    email: str
    otp: str

class ResetModel(BaseModel):
    email: str
    otp: str
    new_password: str

# ---------------- EMAIL ----------------
def send_otp_email(receiver_email, otp):
    sender_email = "akshayasenthil2312@gmail.com"
    sender_password = "ccjmqexgqxupvcjm"

    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(sender_email, sender_password)

    message = f"Subject: DigiAddiX OTP\n\nYour OTP is: {otp}"
    server.sendmail(sender_email, receiver_email, message)
    server.quit()

# ---------------- SIGNUP ----------------
@app.post("/signup")
def signup(user: SignupModel):
    db = SessionLocal()
    email = user.email.lower()

    if db.query(User).filter(User.email == email).first():
        return {"status": "error", "message": "User exists"}

    db.add(User(
        name=user.name,
        age=user.age,
        email=email,
        password=user.password
    ))
    db.commit()

    return {"status": "success", "message": "Signup successful"}

# ---------------- LOGIN ----------------
@app.post("/login")
def login(user: LoginModel):
    db = SessionLocal()
    email = user.email.lower()

    existing = db.query(User).filter(User.email == email).first()

    if not existing:
        return {"status": "error", "message": "User not found"}

    if existing.password != user.password:
        return {"status": "error", "message": "Wrong password"}

    return {"status": "success", "message": "Login successful"}

# ---------------- FORGOT PASSWORD ----------------
@app.post("/forgot-password")
def forgot_password(data: ForgotModel):
    db = SessionLocal()
    email = data.email.lower()

    user = db.query(User).filter(User.email == email).first()
    if not user:
        return {"status": "error", "message": "User not found"}

    otp = random.randint(100000, 999999)
    otp_store[email] = otp

    send_otp_email(email, otp)

    return {"status": "success", "message": "OTP sent"}

# ---------------- VERIFY OTP ----------------
@app.post("/verify-otp")
def verify_otp(data: VerifyOtpModel):
    email = data.email.lower()

    if email not in otp_store:
        return {"status": "error", "message": "OTP expired"}

    if str(otp_store[email]) != str(data.otp):
        return {"status": "error", "message": "Invalid OTP"}

    return {"status": "success", "message": "OTP verified"}

# ---------------- RESET PASSWORD ----------------
@app.post("/reset-password")
def reset_password(data: ResetModel):
    db = SessionLocal()
    email = data.email.lower()

    if email not in otp_store:
        return {"status": "error", "message": "OTP expired"}

    if str(otp_store[email]) != str(data.otp):
        return {"status": "error", "message": "Invalid OTP"}

    user = db.query(User).filter(User.email == email).first()

    user.password = data.new_password
    db.commit()

    otp_store.pop(email, None)

    return {"status": "success", "message": "Password updated"}
@app.post("/predict")
def predict(data: dict):

    email = data.get("email")
    responses = data.get("responses", {})

    screen_map = {
        "0–2 hours": 1,
        "2–4 hours": 2,
        "4–6 hours": 3,
        "More than 6 hours": 4
    }

    usage_map = {
        "Education / work": 1,
        "Communication": 2,
        "Social media": 3,
        "Entertainment": 4
    }

    df = pd.DataFrame([{col: 3 for col in feature_columns}])

    def match_column(key, columns):
        key = key.lower().strip()
        for col in columns:
            if key in col.lower():
                return col
        return None

    for key, val in responses.items():

        if key == "Average daily screen time":
            val = screen_map.get(val, 2)

        if key == "Main phone usage":
            val = usage_map.get(val, 1)

        matched_col = match_column(key, df.columns)

        if matched_col:
            try:
                df.loc[0, matched_col] = int(val)
            except:
                df.loc[0, matched_col] = 3

    df = df.apply(pd.to_numeric, errors="coerce").fillna(3)

    pred = model.predict(df)[0][0]

    # ---------------- CONTROL SCORE ----------------
    ci = ((df[control_cols].mean(axis=1).iloc[0] - 1) / 4) * 100

    # ---------------- RELIABILITY ----------------
    answers = df.values.flatten()

    std = np.std(answers)
    neutral = np.mean(answers == 3)
    unique = len(set(answers))
    high_bias = np.mean(answers >= 4)
    low_bias = np.mean(answers <= 2)

    reliability = 100

    if std < 0.7:
        reliability -= 20

    if neutral > 0.4:
        reliability -= 20

    if unique == 1:
        reliability -= 40
    elif unique <= 2:
        reliability -= 20

    if high_bias > 0.8:
        reliability -= 20

    if low_bias > 0.8:
        reliability -= 20

    reliability = max(0, reliability)

    # ---------------- ASI + BDS ----------------
    asi = np.mean(answers) * 20
    bds = np.sum(answers > 3) * 5

    # ---------------- USER TYPE ----------------
    if pred == "High" and ci >= 50:
        user_type = "Problematic"
    elif pred == "Medium" and ci >= 55:
        user_type = "Problematic"
    elif pred == "Low" and ci >= 65:
        user_type = "Problematic"
    else:
        user_type = "Functional"

    # ---------------- FINAL LOGIC ----------------
    ci_norm = ci
    asi_risk = 100 - asi
    bds_norm = min(100, bds)

    behavior_score = (
        0.4 * ci_norm +
        0.3 * bds_norm +
        0.3 * asi_risk
    )

    usage = data.get("usage", {})
    print("USAGE RECEIVED:", usage)
    screen_time = usage.get("screen_time", 0)
    unlock = usage.get("unlock_count", 0)
    notifications = usage.get("notifications", 0)

    usage_score = min(100, (
        screen_time * 10 +
        unlock * 0.5 +
        notifications * 0.2
    ))

    final_score = int(0.7 * behavior_score + 0.3 * usage_score)

    if pred == "High" or final_score > 75:
        final_risk = "High"
    elif pred == "Medium" or final_score > 50:
        final_risk = "Medium"
    else:
        final_risk = "Low"

    # ---------------- SAVE ----------------
    db = SessionLocal()
    ist = pytz.timezone('Asia/Kolkata')

    db.add(Assessment(
        email=email,
        risk=str(pred),
        final_risk=str(final_risk),
        final_score=int(final_score),
        score=int(ci),
        control_score=int(ci),
        asi=int(asi),
        bds=int(bds),
        reliability=int(reliability),
        user_type=str(user_type),
        created_at=datetime.now(ist)
    ))
    db.commit()

    return {
        "status": "success",
        "final_risk": str(final_risk),
        "final_score": int(final_score),
        "control_score": float(round(ci, 2)),
        "asi": float(round(asi, 2)),
        "bds": int(bds),
        "reliability": int(reliability),
        "user_type": str(user_type)
    }


# ---------------- DASHBOARD ----------------
@app.get("/dashboard/{email}")
def dashboard(email: str):
    db = SessionLocal()

    user = db.query(User).filter(User.email == email).first()

    # 🔥 FIX (IMPORTANT)
    if not user:
        return {
            "status": "error",
            "message": "User not found"
        }

    assessment = db.query(Assessment).filter(
        Assessment.email == email
    ).order_by(Assessment.id.desc()).first()

    if not assessment:
        return {"first_time": True, "name": user.name}

    return {
        "first_time": False,
        "name": user.name,
        "risk": assessment.risk,
        "score": assessment.score
    }

# ---------------- RESULTS ----------------
@app.get("/results/{email}")
def results(email: str):
    db = SessionLocal()

    a = db.query(Assessment).filter(
        Assessment.email == email
    ).order_by(Assessment.id.desc()).first()

    suggestions = []

    if a.reliability < 60:
        suggestions = ["Retake assessment"]

    else:
        if a.final_risk == "Low" and a.user_type == "Functional":
            suggestions = ["Take regular breaks"]

        elif a.final_risk == "Medium" and a.user_type == "Functional":
            suggestions = ["Reduce screen time", "Use focus mode"]

        elif a.final_risk == "Medium" and a.user_type == "Problematic":
            suggestions = ["Frequent alerts", "Usage warning"]

        elif a.final_risk == "High" and a.user_type == "Functional":
            suggestions = ["Strong reminders"]

        elif a.final_risk == "High" and a.user_type == "Problematic":
            suggestions = ["Screen dimming", "Focus mode"]

    return {
        "final_risk": a.final_risk,
        "final_score": a.final_score,
        "control_score": a.control_score,
        "asi": a.asi,
        "bds": a.bds,
        "reliability": a.reliability,
        "user_type": a.user_type,
        "suggestions": suggestions
    }
# ---------------- PROFILE ----------------

@app.get("/profile/{email}")
def get_profile(email: str):
    db = SessionLocal()
    user = db.query(User).filter(User.email == email).first()

    if not user:
        return {"status": "error", "message": "User not found"}

    return {
        "name": user.name,
        "email": user.email
    }


# 🔥 SIMPLE & CORRECT (NO old_email confusion)
@app.post("/update-profile")
def update_profile(data: dict):
    db = SessionLocal()

    user = db.query(User).filter(User.email == data["email"]).first()

    if not user:
        return {"status": "error", "message": "User not found"}

    # 🔥 update name
    user.name = data.get("name", user.name)

    db.commit()

    return {"status": "updated"}


@app.post("/update-password")
def update_password(data: dict):
    db = SessionLocal()

    user = db.query(User).filter(User.email == data["email"]).first()

    if not user:
        return {"status": "error"}

    user.password = data["new_password"]

    db.commit()

    return {"status": "password updated"}


@app.delete("/delete-account/{email}")
def delete_account(email: str):
    db = SessionLocal()

    user = db.query(User).filter(User.email == email).first()

    if not user:
        return {"status": "error"}

    db.delete(user)
    db.commit()

    return {"status": "deleted"}
@app.get("/progress/{email}")
def get_progress(email: str):
    db = SessionLocal()

    records = db.query(Assessment).filter(
        Assessment.email == email
    ).order_by(Assessment.id).all()

    data = []

    for r in records:
        data.append({
            "date": r.created_at.strftime("%Y-%m-%d"),
            "time": r.created_at.strftime("%H:%M"),
            "risk": r.final_risk if r.final_risk else r.risk,
            "user_type": r.user_type,                 # 🔥 ADD
            "final_score": r.final_score,             # 🔥 ADD
            "control": r.control_score,
            "asi": r.asi,
            "bds": r.bds,
            "reliability": r.reliability
        })

    return data
@app.get("/")
def root():
    return {"message": "Running"}