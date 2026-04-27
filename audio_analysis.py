import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FILLER_WORDS = [
    "um", "uh", "like", "actually", "basically", "you know", "so", "hmm"
]


class AudioAnalyzer:
    def __init__(self):
        self.transcript_parts = []

    def add_text(self, text: str):
        if text and text.strip():
            self.transcript_parts.append(text.strip())

    def get_transcript(self) -> str:
        return " ".join(self.transcript_parts).strip()

    def keyword_match_score(self, transcript: str, keywords: list[str]) -> float:
        if not transcript.strip() or not keywords:
            return 0.0
        text = transcript.lower()
        found = 0
        for kw in keywords:
            if kw.lower() in text:
                found += 1
        return round((found / len(keywords)) * 100, 2)

    def filler_word_score(self, transcript: str):
        words = re.findall(r"\b\w+\b", transcript.lower())
        if not words:
            return 0.0, {}
        counts = Counter(words)
        filler_count = sum(counts.get(word, 0) for word in FILLER_WORDS if " " not in word)
        for phrase in FILLER_WORDS:
            if " " in phrase:
                filler_count += transcript.lower().count(phrase)
        ratio = filler_count / max(len(words), 1)
        score = max(0.0, 100 - ratio * 500)
        detail = {word: counts.get(word, 0) for word in FILLER_WORDS if " " not in word and counts.get(word, 0) > 0}
        return round(score, 2), detail

    def answer_relevance_score(self, question: str, ideal_answer: str, transcript: str) -> float:
        if not transcript.strip():
            return 0.0
        docs = [question, ideal_answer, transcript]
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(docs)
        sim1 = cosine_similarity(tfidf[2:3], tfidf[0:1])[0][0]
        sim2 = cosine_similarity(tfidf[2:3], tfidf[1:2])[0][0]
        score = ((sim1 + sim2) / 2) * 100
        return round(float(score), 2)

    def communication_score(self, transcript: str) -> float:
        words = re.findall(r"\b\w+\b", transcript)
        word_count = len(words)
        if word_count == 0:
            return 0.0
        if word_count < 12:
            base = 35
        elif word_count < 25:
            base = 55
        elif word_count < 50:
            base = 75
        else:
            base = 85

        filler_score, _ = self.filler_word_score(transcript)
        final_score = 0.6 * base + 0.4 * filler_score
        return round(final_score, 2)

    def analyze_answer(self, question_obj: dict):
        transcript = self.get_transcript()
        kw_score = self.keyword_match_score(transcript, question_obj["keywords"])
        relevance_score = self.answer_relevance_score(
            question_obj["question"], question_obj["ideal_answer"], transcript
        )
        filler_score, filler_detail = self.filler_word_score(transcript)
        communication = self.communication_score(transcript)
        word_count = len(re.findall(r"\b\w+\b", transcript))

        technical = round(0.45 * kw_score + 0.55 * relevance_score, 2)

        return {
            "transcript": transcript,
            "keyword_score": kw_score,
            "relevance_score": relevance_score,
            "technical_score": technical,
            "filler_score": filler_score,
            "filler_detail": filler_detail,
            "communication_score": communication,
            "word_count": word_count,
        }
