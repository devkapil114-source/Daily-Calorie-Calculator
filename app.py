"""
DesiFit: Pakistani Calorie & BMI Calculator
A Streamlit demo for adults. Nutrition values are estimates and not medical advice.
"""

import os
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="DesiFit: Pakistani Calorie & BMI Calculator",
    page_icon="🍲",
    layout="wide",
)

ACTIVITY_LEVELS = {
    "Sedentary": 1.2,
    "Lightly Active": 1.375,
    "Moderately Active": 1.55,
    "Very Active": 1.725,
    "Extra Active": 1.9,
}
GOAL_ADJUSTMENTS = {
    "Maintain Weight": 0,
    "Weight Loss": -500,
    "Weight Gain": 400,
}

# Approximate values per listed serving. Actual values vary with recipe,
# oil/ghee, restaurant, serving size, and preparation method.
FOODS: List[Dict] = [
    {"Food": "Whole Wheat Chapati/Roti", "Category": "Roti & Rice", "Serving": "1 medium", "Calories": 120, "Protein": 3.5, "Carbs": 20, "Fats": 3},
    {"Food": "Tandoori Naan", "Category": "Roti & Rice", "Serving": "1 full", "Calories": 260, "Protein": 8, "Carbs": 48, "Fats": 4},
    {"Food": "Aloo Paratha", "Category": "Roti & Rice", "Serving": "1 medium", "Calories": 290, "Protein": 6, "Carbs": 42, "Fats": 11},
    {"Food": "Plain Paratha", "Category": "Roti & Rice", "Serving": "1 medium", "Calories": 280, "Protein": 5, "Carbs": 36, "Fats": 13},
    {"Food": "Chicken Biryani", "Category": "Roti & Rice", "Serving": "1 plate", "Calories": 520, "Protein": 28, "Carbs": 65, "Fats": 16},
    {"Food": "Steamed Basmati Rice", "Category": "Roti & Rice", "Serving": "1 cup", "Calories": 205, "Protein": 4, "Carbs": 45, "Fats": 0.5},
    {"Food": "Chicken Karahi", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 330, "Protein": 32, "Carbs": 8, "Fats": 19},
    {"Food": "Daal Chana/Masoor", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 230, "Protein": 14, "Carbs": 34, "Fats": 5},
    {"Food": "Beef Nihari", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 430, "Protein": 30, "Carbs": 12, "Fats": 28},
    {"Food": "Haleem", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 350, "Protein": 22, "Carbs": 38, "Fats": 12},
    {"Food": "Palak Paneer/Saag", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 280, "Protein": 13, "Carbs": 14, "Fats": 18},
    {"Food": "Bhindi Masala", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 180, "Protein": 4, "Carbs": 16, "Fats": 11},
    {"Food": "Aloo Gosht", "Category": "Curries & Daal", "Serving": "1 bowl", "Calories": 340, "Protein": 24, "Carbs": 22, "Fats": 17},
    {"Food": "Anda Omelette", "Category": "Breakfast & Snacks", "Serving": "2 eggs", "Calories": 220, "Protein": 14, "Carbs": 2, "Fats": 17},
    {"Food": "Halwa Puri", "Category": "Breakfast & Snacks", "Serving": "1 puri + chana", "Calories": 430, "Protein": 11, "Carbs": 60, "Fats": 17},
    {"Food": "Samosa", "Category": "Breakfast & Snacks", "Serving": "1 piece", "Calories": 260, "Protein": 5, "Carbs": 28, "Fats": 14},
    {"Food": "Pakora", "Category": "Breakfast & Snacks", "Serving": "4 pieces", "Calories": 240, "Protein": 6, "Carbs": 25, "Fats": 13},
    {"Food": "Dahi/Yogurt", "Category": "Breakfast & Snacks", "Serving": "1 bowl", "Calories": 120, "Protein": 7, "Carbs": 9, "Fats": 6},
    {"Food": "Doodh Patti Chai", "Category": "Beverages & Sweets", "Serving": "1 cup with sugar", "Calories": 120, "Protein": 4, "Carbs": 16, "Fats": 4},
    {"Food": "Lassi (Sweet)", "Category": "Beverages & Sweets", "Serving": "1 glass", "Calories": 220, "Protein": 7, "Carbs": 32, "Fats": 7},
    {"Food": "Lassi (Salted)", "Category": "Beverages & Sweets", "Serving": "1 glass", "Calories": 150, "Protein": 7, "Carbs": 12, "Fats": 7},
    {"Food": "Gulab Jamun", "Category": "Beverages & Sweets", "Serving": "1 piece", "Calories": 150, "Protein": 3, "Carbs": 25, "Fats": 5},
    {"Food": "Kheer", "Category": "Beverages & Sweets", "Serving": "1 small bowl", "Calories": 210, "Protein": 6, "Carbs": 34, "Fats": 6},
]
FOOD_DF = pd.DataFrame(FOODS)

# Current production model IDs from Groq's model documentation.
GROQ_MODELS = {
    "GPT-OSS 120B (recommended)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (faster)": "openai/gpt-oss-20b",
    "Qwen 3.8 27B": "qwen/qwen3.8-27b",
}


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Return adult BMI."""
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)


def bmi_category(bmi: float) -> str:
    """Classify adult BMI using the requested broad categories."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal Weight"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def calculate_bmr(gender: str, weight_kg: float, height_cm: float, age: int) -> float:
    """Calculate BMR using Mifflin-St Jeor."""
    base = (10 * weight_kg) + (6.25 * height_cm) - (5 * age)
    return base + 5 if gender == "Male" else base - 161


def get_groq_key() -> str:
    """Read key from environment, Streamlit secrets, or session-only input."""
    key = os.environ.get("GROQ_API_KEY", "")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return st.session_state.get("groq_key_input", "")


def generate_meal_plan(
    api_key: str,
    model: str,
    bmi: float,
    target_calories: int,
    goal: str,
) -> str:
    """Generate a Pakistani meal plan using Groq."""
    client = Groq(api_key=api_key)
    system_prompt = """
You are a cautious Pakistani food and nutrition assistant. Create a practical,
one-day Pakistani Desi meal-plan example with these headings:
Nashta, Dopahar ka Khana, Shaam ki Chai, Raat ka Khana.
Use familiar foods such as roti, daal, seasonal sabzi, chicken, fish, rice,
dahi, fruit and water. Include sensible serving descriptions and practical
preparation tips (for example, moderate oil/ghee and grilled/tandoori options).
Do not promise an exact calorie match: food energy varies by recipe and portion.
Do not diagnose, prescribe, encourage crash diets, fasting, meal skipping,
or extreme restriction. Include a note that estimates are approximate and
that a registered dietitian should individualize clinical diets.
"""
    user_prompt = (
        f"Adult user profile: BMI {bmi:.1f}; estimated daily energy target "
        f"{target_calories} kcal; stated goal: {goal}. "
        "Give a balanced, culturally appropriate meal-plan example and clearly "
        "label any calorie figures as estimates."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=1200,
    )
    return response.choices[0].message.content or "No meal plan was returned."


st.title("🍲 DesiFit")
st.caption("Pakistani Desi food nutrition estimates, adult energy calculations, and AI meal ideas.")

with st.sidebar:
    st.header("Your details")
    gender = st.selectbox("Gender (Mifflin-St Jeor)", ["Male", "Female"])
    age = st.number_input("Age (years)", min_value=15, max_value=100, value=25, step=1)
    height_unit = st.radio("Height unit", ["Centimeters", "Feet & Inches"])
    if height_unit == "Centimeters":
        height_cm = float(st.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5))
    else:
        feet = st.number_input("Feet", min_value=3, max_value=7, value=5, step=1)
        inches = st.number_input("Inches", min_value=0, max_value=11, value=7, step=1)
        height_cm = (feet * 12 + inches) * 2.54

    weight_kg = float(st.number_input("Weight (kg)", min_value=25.0, max_value=300.0, value=70.0, step=0.5))
    activity = st.selectbox("Activity level", list(ACTIVITY_LEVELS.keys()))
    goal = st.selectbox("Fitness goal", list(GOAL_ADJUSTMENTS.keys()))
    st.divider()
    st.subheader("Groq AI settings")
    model_label = st.selectbox("Groq model", list(GROQ_MODELS.keys()))
    env_key_present = bool(os.environ.get("GROQ_API_KEY"))
    try:
        secret_key_present = bool(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        secret_key_present = False
    if not (env_key_present or secret_key_present):
        st.text_input(
            "Groq API key (session only)",
            type="password",
            key="groq_key_input",
            help="Used only for this running session; do not paste keys into source code.",
        )
    st.caption("API key is read from environment, Streamlit secrets, or this temporary field.")

# The app intentionally gates calorie calculations and calorie logging to adults.
# Adolescent growth needs are not safely estimated by adult BMI/BMR/TDEE formulas.
is_adult = age >= 18

if not is_adult:
    st.warning(
        "DesiFit's BMI categories, adult BMR/TDEE equations, calorie targets, "
        "calorie logging, and AI calorie-based meal plans are for adults (18+) only. "
        "For anyone under 18, growth and nutrition needs should be assessed by a "
        "qualified pediatric clinician or registered dietitian. Focus on regular, "
        "balanced meals rather than calorie targets."
    )
    st.subheader("Balanced Pakistani meal ideas")
    st.markdown(
        "- **Nashta:** egg with roti, fruit, and milk or dahi.\n"
        "- **Lunch:** daal or chicken with roti/rice and seasonal vegetables.\n"
        "- **Snack:** fruit, yogurt, or roasted chana.\n"
        "- **Dinner:** fish/chicken/daal, vegetables, and roti.\n\n"
        "These are general food ideas, not a prescribed diet."
    )
else:
    bmi = calculate_bmi(weight_kg, height_cm)
    bmr = calculate_bmr(gender, weight_kg, height_cm, int(age))
    tdee = bmr * ACTIVITY_LEVELS[activity]
    target_calories = max(1200, round(tdee + GOAL_ADJUSTMENTS[goal]))

    tab_metrics, tab_logger, tab_ai = st.tabs([
        "📊 BMI & Calorie Targets",
        "🍛 Desi Food Calorie Logger",
        "🤖 AI Desi Dietitian (Groq)",
    ])

    with tab_metrics:
        st.subheader("Your estimated health metrics")
        c1, c2, c3 = st.columns(3)
        category = bmi_category(bmi)
        c1.metric("BMI", f"{bmi:.1f}", category)
        c2.metric("BMR", f"{bmr:,.0f} kcal/day")
        c3.metric("Estimated TDEE", f"{tdee:,.0f} kcal/day")
        st.metric("Daily energy estimate after goal adjustment", f"{target_calories:,} kcal/day")
        st.caption(
            "BMI is a screening measure, not a diagnosis. BMI cut-offs can vary by "
            "population; these are broad adult categories. BMR/TDEE and food values "
            "are estimates, not clinical prescriptions."
        )
        if category == "Normal Weight":
            st.success("Your BMI falls in the broad adult normal-weight category.")
        elif category == "Underweight":
            st.info("BMI is below the broad adult reference range. A clinician can assess your overall health and nutritional needs.")
        else:
            st.info("BMI is a screening result only. A healthcare professional can interpret it alongside other health measures.")

    with tab_logger:
        st.subheader("Log today's Pakistani Desi foods")
        st.caption("Select a food and serving count. Values are approximate and depend on the recipe.")
        food_names = FOOD_DF["Food"].tolist()
        selected_food = st.selectbox("Food item", food_names)
        selected_row = FOOD_DF.loc[FOOD_DF["Food"] == selected_food].iloc[0]
        st.write(f"Serving: **{selected_row['Serving']}**")
        quantity = st.number_input("Number of servings", min_value=0.25, max_value=20.0, value=1.0, step=0.25)
        if st.button("Add food to today's log", type="primary"):
            entry = {
                "Food": selected_food,
                "Servings": float(quantity),
                "Calories": round(float(selected_row["Calories"]) * quantity),
                "Protein (g)": round(float(selected_row["Protein"]) * quantity, 1),
                "Carbs (g)": round(float(selected_row["Carbs"]) * quantity, 1),
                "Fats (g)": round(float(selected_row["Fats"]) * quantity, 1),
            }
            st.session_state.setdefault("food_log", []).append(entry)

        log = st.session_state.get("food_log", [])
        if log:
            log_df = pd.DataFrame(log)
            st.dataframe(log_df, use_container_width=True, hide_index=True)
            total_calories = int(log_df["Calories"].sum())
            total_protein = log_df["Protein (g)"].sum()
            total_carbs = log_df["Carbs (g)"].sum()
            total_fats = log_df["Fats (g)"].sum()
            st.metric("Logged energy (estimate)", f"{total_calories:,} kcal")
            st.progress(min(total_calories / target_calories, 1.0))
            st.caption(f"{total_calories:,} of {target_calories:,} kcal estimated daily target. This comparison is informational, not a limit.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Protein", f"{total_protein:.1f} g")
            m2.metric("Carbohydrates", f"{total_carbs:.1f} g")
            m3.metric("Fat", f"{total_fats:.1f} g")
            if st.button("Clear today's log"):
                st.session_state["food_log"] = []
                st.rerun()
        else:
            st.info("Your food log is empty. Add a food item to begin.")

        with st.expander("View the built-in food database"):
            st.dataframe(FOOD_DF, use_container_width=True, hide_index=True)

    with tab_ai:
        st.subheader("AI-generated Pakistani meal-plan example")
        st.write(
            "Generate a balanced one-day Desi meal-plan example using your adult "
            "energy estimate. The AI output is not a clinical diet prescription."
        )
        if st.button("Generate AI Pakistani Meal Plan", type="primary"):
            api_key = get_groq_key()
            if not api_key:
                st.error("Groq API key not found. Add GROQ_API_KEY to your environment or Streamlit secrets, or enter it in the sidebar.")
            else:
                with st.spinner("Preparing your Desi meal-plan example..."):
                    try:
                        result = generate_meal_plan(
                            api_key=api_key,
                            model=GROQ_MODELS[model_label],
                            bmi=bmi,
                            target_calories=target_calories,
                            goal=goal,
                        )
                        st.markdown(result)
                    except Exception as exc:
                        # Avoid exposing credentials or full request internals.
                        message = str(exc).lower()
                        if "401" in message or "authentication" in message:
                            st.error("Groq authentication failed. Check that your API key is valid.")
                        elif "429" in message or "rate limit" in message:
                            st.error("Groq rate limit reached. Wait a little and try again.")
                        else:
                            st.error("The Groq request could not be completed. Check your connection, model availability, and API key, then try again.")
        st.caption("Model availability can change. Check Groq's current model catalogue if a selected model is unavailable.")
