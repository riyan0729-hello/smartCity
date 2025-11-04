# app.py
import os
import io
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

# Google Generative AI SDK
import google.generativeai as genai


# ------------------------------------------------------------------------------
# Environment & SDK setup
# ------------------------------------------------------------------------------
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY not found in environment variables. "
        "Set it in your .env or environment before running the app."
    )

genai.configure(api_key=API_KEY)

# ------------------------------------------------------------------------------
# Flask app
# ------------------------------------------------------------------------------
app = Flask(__name__)


# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------

def error_response(message: str, status: int = 400):
    """Consistent JSON error shape."""
    return jsonify({"error": message}), status


def pick_supported_model() -> str:
    """
    Pick a Gemini model that supports generateContent, preferring "flash" variants.
    Falls back to widely available models if necessary.

    Returns:
        A model id string suitable for genai.GenerativeModel(...)
    """
    # Prefer stable aliases first (Google keeps these updated).
    preferred = [
        "gemini-flash-latest",
        "gemini-1.5-flash-8b",
        "gemini-1.5-flash",
        "gemini-1.5-pro",          # reasonable fallback
        "gemini-pro"               # legacy fallback
    ]

    # Try preferred names directly (will validate on first use)
    for name in preferred:
        try:
            _ = genai.GenerativeModel(name)  # no call yet; will fail later if invalid
            return name
        except Exception:
            continue

    # If none of the preferred names worked, list models and pick one that supports generateContent
    try:
        supported = []
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                # m.name is often "models/<id>", we need just the id part
                mid = (m.name or "").split("/")[-1]
                supported.append(mid)

        # Prefer "flash" types if available
        flash_like = [mid for mid in supported if "flash" in mid.lower()]
        if flash_like:
            return flash_like[0]

        # Otherwise, return the first supported model
        if supported:
            return supported[0]
    except Exception:
        pass

    # Absolute last resort
    return "gemini-pro"


# ------------------------------------------------------------------------------
# Data processing
# ------------------------------------------------------------------------------

REQUIRED_COLUMNS = {"date", "Appliances"}  # minimal columns your logic depends on


def clean_and_process_data(file_stream: io.StringIO) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Read CSV into a DataFrame, coerce types, add time features, de-dup.

    Returns:
        (df, error_message) where df is None on failure and error_message is None on success.
    """
    try:
        # Robust read with basic safety options
        df = pd.read_csv(
            file_stream,
            on_bad_lines="skip"  # pandas >= 1.3
        )
    except Exception as e:
        return None, f"Error reading CSV: {e}. Ensure it's a valid comma-separated file."

    # Basic schema check
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return None, (
            f"CSV is missing required column(s): {', '.join(sorted(missing))}. "
            f"Found columns: {', '.join(df.columns.astype(str))}"
        )

    try:
        # Replace placeholder junk with NaN and coerce numeric cols (except known non-numeric)
        df.replace("#####", np.nan, inplace=True)

        # Convert all non-'date' columns (except obviously categorical) to numeric where possible
        for col in df.columns:
            if col != "date":
                df[col] = pd.to_numeric(df[col], errors="ignore")

        # Drop blatant empties
        df.dropna(how="all", inplace=True)

        # Clean date
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df.dropna(subset=["date"], inplace=True)

        # Remove duplicates
        df.drop_duplicates(inplace=True)

        # Time features
        df["hour"] = df["date"].dt.hour
        df["day_of_week"] = df["date"].dt.day_name()

        return df, None
    except Exception as e:
        return None, f"Error processing CSV rows: {e}"


def get_actionable_insights(df: pd.DataFrame) -> str:
    """
    Compute technical insights needed for the AI report.
    Assumes df has: date, Appliances, hour, day_of_week; may have T_out, lights.
    """
    # Hourly stats
    hourly_usage = df.groupby("hour")["Appliances"].mean()
    peak_usage_hour = int(hourly_usage.idxmax()) if not hourly_usage.empty else 0
    max_avg_usage = float(hourly_usage.max()) if not hourly_usage.empty else 0.0

    avg_usage = float(df["Appliances"].mean()) if "Appliances" in df else 0.0
    peak_vs_avg_increase = ((max_avg_usage / avg_usage - 1) * 100) if avg_usage else 0.0

    # Weekday/weekend
    weekend_days = ["Saturday", "Sunday"]
    weekday_mask = ~df["day_of_week"].isin(weekend_days)
    weekday_usage = float(df.loc[weekday_mask, "Appliances"].mean()) if weekday_mask.any() else 0.0
    weekend_usage = float(df.loc[~weekday_mask, "Appliances"].mean()) if (~weekday_mask).any() else 0.0

    # Day vs night
    night_hours = {22, 23, 0, 1, 2, 3, 4, 5, 6}
    night_mask = df["hour"].isin(night_hours)
    night_usage = float(df.loc[night_mask, "Appliances"].mean()) if night_mask.any() else 0.0
    day_usage = float(df.loc[~night_mask, "Appliances"].mean()) if (~night_mask).any() else 0.0

    # Temperature correlation (optional)
    if "T_out" in df.columns:
        # Ensure numeric for correlation
        t_corr = df["Appliances"].corr(pd.to_numeric(df["T_out"], errors="coerce"))
        temp_correlation = float(t_corr) if not pd.isna(t_corr) else 0.0
    else:
        temp_correlation = 0.0

    # Lights share (optional)
    lights_usage = float(df["lights"].sum()) if "lights" in df.columns else 0.0
    appliances_usage_sum = float(df["Appliances"].sum()) if "Appliances" in df.columns else 0.0
    denom = appliances_usage_sum + lights_usage
    lights_percentage = (lights_usage / denom * 100.0) if denom > 0 else 0.0

    technical_insights = (
        f"- Peak Energy Consumption Hour: The busiest hour is {peak_usage_hour}:00, "
        f"with an average usage of {max_avg_usage:.2f} Wh. This is {peak_vs_avg_increase:.1f}% higher than the daily average.\n"
        f"- Weekday vs. Weekend Pattern: Average energy usage is {weekday_usage:.2f} Wh on weekdays compared to {weekend_usage:.2f} Wh on weekends.\n"
        f"- Day vs. Night Pattern: The average consumption during the day is {day_usage:.2f} Wh, while overnight it drops to {night_usage:.2f} Wh.\n"
        f"- External Temperature Influence: Correlation between appliance energy use and outside temperature (T_out) is {temp_correlation:.2f}.\n"
        f"- Lighting's Share of Energy: Lights account for ~{lights_percentage:.2f}% of (Appliances + Lights).\n"
    )
    return technical_insights


def generate_ai_report(technical_insights: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Generate the user-facing report using Gemini.
    Returns:
        (report_text, model_used, error_message)
    """
    prompt = f"""
You are an expert energy efficiency consultant creating a report for a homeowner or building manager who is not a data expert.
Your tone should be helpful, clear, and encouraging.

Analyze the following technical data summary and convert it into a simple, actionable report.

Technical Data Findings:
{technical_insights}

Your Response Format:
1) Start with a friendly, one-paragraph summary of the building's main energy habits.
2) Create a section titled "Key Recommendations for Energy Savings".
3) Provide 3–4 actionable recommendations in a bulleted list.
4) For EACH recommendation, include:
   - Observation:
   - Actionable Tip:
   - Why It Helps:
"""

    try:
        model_name = pick_supported_model()
        model = genai.GenerativeModel(model_name)
        resp = model.generate_content(prompt)

        text = getattr(resp, "text", None)
        if not text:
            # Some SDK variants place text in candidates/parts
            candidates = getattr(resp, "candidates", []) or []
            pieces = []
            for c in candidates:
                content = getattr(c, "content", None)
                if content and getattr(content, "parts", None):
                    for p in content.parts:
                        if getattr(p, "text", None):
                            pieces.append(p.text)
            text = "\n".join(pieces).strip() if pieces else None

        if not text:
            return None, model_name, "The model returned an empty response."

        return text, model_name, None

    except Exception as e:
        return None, None, f"Error generating AI report: {e}"


def get_chart_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Prepare small JSON payloads your frontend can chart.
    """
    charts: Dict[str, Any] = {}

    # Hourly average usage
    if "hour" in df.columns and "Appliances" in df.columns:
        hourly_avg = df.groupby("hour")["Appliances"].mean().reset_index()
        charts["hourly_avg"] = {
            "labels": hourly_avg["hour"].astype(int).tolist(),
            "data": hourly_avg["Appliances"].round(2).tolist(),
        }
    else:
        charts["hourly_avg"] = {"labels": [], "data": []}

    # Weekday vs Weekend
    if "day_of_week" in df.columns and "Appliances" in df.columns:
        weekend_days = {"Saturday", "Sunday"}
        df = df.copy()
        df["day_type"] = df["day_of_week"].apply(lambda x: "Weekend" if x in weekend_days else "Weekday")
        day_type_avg = (
            df.groupby("day_type")["Appliances"].mean()
            .reindex(["Weekday", "Weekend"])
            .reset_index()
        )
        charts["day_type_avg"] = {
            "labels": day_type_avg["day_type"].fillna("").tolist(),
            "data": day_type_avg["Appliances"].fillna(0).round(2).tolist(),
        }
    else:
        charts["day_type_avg"] = {"labels": ["Weekday", "Weekend"], "data": [0, 0]}

    # Temperature vs Appliances (optional)
    if "T_out" in df.columns and "Appliances" in df.columns:
        sample_df = df.copy()
        if len(sample_df) > 1000:
            sample_df = sample_df.sample(n=1000, random_state=42)
        sample_df = sample_df.sort_values(by="T_out")

        charts["temp_vs_appliances"] = {
            "x": pd.to_numeric(sample_df["T_out"], errors="coerce").round(2).fillna(0).tolist(),
            "y": pd.to_numeric(sample_df["Appliances"], errors="coerce").round(2).fillna(0).tolist(),
        }
    else:
        charts["temp_vs_appliances"] = {"x": [], "y": []}

    return charts


# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------

@app.route("/")
def index():
    # Expect a templates/index.html if you use a UI; otherwise return a simple ok
    try:
        return render_template("index.html")
    except Exception:
        return "OK", 200


@app.route("/analyze", methods=["POST"])
def analyze():
    # Validate file presence
    if "file" not in request.files:
        return error_response("No file part found in request.", 400)

    file = request.files["file"]
    if not file or file.filename == "":
        return error_response("No selected file.", 400)

    if not file.filename.lower().endswith(".csv"):
        return error_response("Invalid file type. Please upload a .csv file.", 400)

    try:
        # Read the uploaded CSV into an in-memory text stream
        file_stream = io.StringIO(file.stream.read().decode("utf-8", errors="ignore"), newline=None)
    except Exception as e:
        return error_response(f"Failed to read uploaded file: {e}", 400)

    # Process CSV
    df, err = clean_and_process_data(file_stream)
    if err:
        return error_response(err, 400)

    if df is None or df.empty:
        return error_response(
            "The processed data is empty. The CSV might not contain valid rows after cleaning.",
            400
        )

    # Compute insights
    try:
        insights = get_actionable_insights(df)
    except Exception as e:
        return error_response(f"Failed computing insights: {e}", 500)

    # Ask Gemini to produce a friendly report
    report, model_used, ai_err = generate_ai_report(insights)
    if ai_err:
        # Still return charts so the UI can render something
        charts = get_chart_data(df)
        return jsonify({
            "report": None,
            "model": model_used,
            "charts": charts,
            "warning": ai_err
        }), 502

    # Prepare charts
    charts = get_chart_data(df)

    return jsonify({
        "report": report,
        "model": model_used,
        "charts": charts
    })


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Set host/port as needed; debug only for development
    app.run(debug=True)
