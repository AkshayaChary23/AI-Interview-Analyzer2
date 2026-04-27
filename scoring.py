from utils import normalize_score, get_feedback_band


def combine_scores(video_summary: dict, audio_summary: dict):
    eye_contact = normalize_score(video_summary.get("eye_contact_score", 0))
    face_centered = normalize_score(video_summary.get("face_centered_score", 0))
    visual_conf = normalize_score(video_summary.get("visual_confidence_score", 0))
    technical = normalize_score(audio_summary.get("technical_score", 0))
    communication = normalize_score(audio_summary.get("communication_score", 0))

    confidence_score = round((0.5 * visual_conf + 0.3 * eye_contact + 0.2 * face_centered), 2)
    overall = round(
        0.35 * technical +
        0.25 * communication +
        0.25 * confidence_score +
        0.15 * eye_contact,
        2,
    )

    strengths = []
    improvements = []

    if technical >= 70:
        strengths.append("Good technical relevance in answers")
    else:
        improvements.append("Improve answer relevance to the asked question")

    if communication >= 70:
        strengths.append("Good communication quality")
    else:
        improvements.append("Speak more clearly and avoid too many filler words")

    if eye_contact >= 70:
        strengths.append("Good eye contact with the camera")
    else:
        improvements.append("Try to look at the camera more often")

    if face_centered >= 70:
        strengths.append("Good face positioning during interview")
    else:
        improvements.append("Keep your face centered in the frame")

    if confidence_score >= 70:
        strengths.append("Confident overall visual presentation")
    else:
        improvements.append("Maintain stable posture and calm delivery")

    return {
        "technical_score": technical,
        "communication_score": communication,
        "confidence_score": confidence_score,
        "eye_contact_score": eye_contact,
        "face_centered_score": face_centered,
        "overall_score": overall,
        "band": get_feedback_band(overall),
        "strengths": strengths,
        "improvements": improvements,
    }
