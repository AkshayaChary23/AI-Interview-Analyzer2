from pathlib import Path


def ensure_reports_folder():
    Path("reports").mkdir(exist_ok=True)


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def normalize_score(score, min_value=0, max_value=100):
    score = safe_float(score)
    return max(min_value, min(max_value, score))


def get_feedback_band(score: float):
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Improvement"
