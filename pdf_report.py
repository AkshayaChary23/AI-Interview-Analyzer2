from datetime import datetime
from fpdf import FPDF
from utils import ensure_reports_folder


def generate_pdf_report(user_name: str, language: str, question_count: int,
                        final_summary: dict, question_results: list[dict]) -> str:
    ensure_reports_folder()
    filename = f"reports/{user_name.replace(' ', '_')}_{language}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "AI Interview Analyzer Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, f"Candidate: {user_name}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Language: {language}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Questions Attempted: {question_count}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Generated On: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Final Scores", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", size=11)
    for key in [
        "overall_score", "technical_score", "communication_score",
        "confidence_score", "eye_contact_score", "face_centered_score"
    ]:
        label = key.replace("_", " ").title()
        value = final_summary.get(key, 0)
        pdf.cell(0, 8, f"{label}: {value}", new_x="LMARGIN", new_y="NEXT")

    pdf.cell(0, 8, f"Performance Band: {final_summary.get('band', 'N/A')}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Strengths", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    strengths = final_summary.get("strengths", []) or ["No major strengths recorded"]
    for item in strengths:
        pdf.multi_cell(0, 8, f"- {item}")

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Areas to Improve", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    improvements = final_summary.get("improvements", []) or ["No major improvement points recorded"]
    for item in improvements:
        pdf.multi_cell(0, 8, f"- {item}")

    for idx, result in enumerate(question_results, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, f"Question {idx}", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 8, f"Question: {result.get('question', '')}")
        pdf.ln(1)
        pdf.multi_cell(0, 8, f"Transcript: {result.get('transcript', '')}")
        pdf.ln(1)
        pdf.cell(0, 8, f"Technical Score: {result.get('technical_score', 0)}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 8, f"Communication Score: {result.get('communication_score', 0)}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 8, f"Eye Contact Score: {result.get('eye_contact_score', 0)}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 8, f"Confidence Score: {result.get('confidence_score', 0)}", new_x="LMARGIN", new_y="NEXT")

    pdf.output(filename)
    return filename
