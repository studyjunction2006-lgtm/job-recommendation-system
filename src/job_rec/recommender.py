"""Hybrid TF-IDF + skill-coverage + preference job recommendation engine."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import EXPERIENCE_ORDER, Job, Recommendation, UserProfile
from .skills import extract_skills, normalize_skill

DEFAULT_JOBS_PATH = Path(__file__).resolve().parents[2] / "data" / "jobs.json"


def load_jobs(path: Path | str | None = None) -> list[Job]:
    """Load job postings from a JSON file."""
    jobs_path = Path(path) if path is not None else DEFAULT_JOBS_PATH
    with jobs_path.open("r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    jobs: list[Job] = []
    for item in raw_items:
        jobs.append(
            Job(
                id=item["id"],
                title=item["title"],
                company=item["company"],
                location=item["location"],
                work_mode=item["work_mode"],
                experience_level=item["experience_level"],
                min_years=int(item["min_years"]),
                salary_min=int(item["salary_min"]),
                salary_max=int(item["salary_max"]),
                currency=item.get("currency", "USD"),
                category=item["category"],
                required_skills=[normalize_skill(s) for s in item.get("required_skills", [])],
                nice_to_have_skills=[normalize_skill(s) for s in item.get("nice_to_have_skills", [])],
                summary=item["summary"],
                description=item["description"],
            )
        )
    return jobs


def _job_to_document(job: Job) -> str:
    """Build a weighted text representation of a job for TF-IDF indexing.

    Repeating title, category, and required skills gives higher weight to core
    role identity and required technologies over boilerplate prose.
    """
    req = " ".join(job.required_skills)
    nice = " ".join(job.nice_to_have_skills)
    return " ".join(
        [
            job.title,
            job.title,
            job.title,
            job.category,
            job.category,
            req,
            req,
            nice,
            job.summary,
            job.description,
        ]
    )


def _experience_fit(user_level: str, job_level: str) -> float:
    """Compute experience alignment in [0.0, 1.0]."""
    if not user_level or user_level == "Any":
        return 1.0
    u_rank = EXPERIENCE_ORDER.get(user_level)
    j_rank = EXPERIENCE_ORDER.get(job_level)
    if u_rank is None or j_rank is None:
        return 0.7
    diff = abs(u_rank - j_rank)
    if diff == 0:
        return 1.0
    if diff == 1:
        # Slightly less penalty if candidate is more senior than job vs. under-leveled.
        return 0.75 if u_rank > j_rank else 0.65
    return 0.25


def _work_mode_multiplier(preferred: str, job_mode: str) -> float:
    """Soft preference multiplier when strict filtering is disabled."""
    if not preferred or preferred == "Any":
        return 1.0
    if preferred.lower() == job_mode.lower():
        return 1.05
    if preferred.lower() == "remote" and job_mode.lower() == "hybrid":
        return 0.93
    return 0.85


class JobRecommender:
    """Fast, explainable hybrid job recommender using TF-IDF and skill overlap."""

    def __init__(self, jobs: list[Job] | None = None) -> None:
        self.jobs: list[Job] = jobs if jobs is not None else load_jobs()
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        corpus = [_job_to_document(job) for job in self.jobs]
        self._job_matrix = self._vectorizer.fit_transform(corpus) if corpus else None

    def _collect_user_skills(self, profile: UserProfile) -> set[str]:
        explicit = {normalize_skill(s) for s in profile.skills if s.strip()}
        extracted_resume = set(extract_skills(profile.resume_text))
        extracted_role = set(extract_skills(profile.target_role))
        return explicit | extracted_resume | extracted_role

    def _passes_strict_filters(self, job: Job, profile: UserProfile) -> bool:
        if profile.min_salary > 0 and job.salary_max < profile.min_salary:
            return False
        if not profile.strict_filters:
            return True
        if profile.work_mode != "Any" and job.work_mode.lower() != profile.work_mode.lower():
            return False
        if (
            profile.experience_level != "Any"
            and job.experience_level.lower() != profile.experience_level.lower()
        ):
            return False
        return True

    def recommend(
        self,
        profile: UserProfile,
        top_k: int = 10,
    ) -> list[Recommendation]:
        """Rank jobs for a user profile and return top-k explainable recommendations."""
        if not self.jobs or top_k <= 0:
            return []

        user_skills = self._collect_user_skills(profile)
        query_parts = [
            profile.target_role,
            profile.target_role,
            " ".join(sorted(user_skills)),
            profile.resume_text,
        ]
        query_text = " ".join(part.strip() for part in query_parts if part and part.strip())

        if query_text and self._job_matrix is not None:
            query_vec = self._vectorizer.transform([query_text])
            raw_sims = cosine_similarity(query_vec, self._job_matrix).ravel()
        else:
            raw_sims = [0.0] * len(self.jobs)

        scored: list[Recommendation] = []
        for idx, job in enumerate(self.jobs):
            if not self._passes_strict_filters(job, profile):
                continue

            req_set = set(job.required_skills)
            nice_set = set(job.nice_to_have_skills)

            matched_req = sorted(req_set & user_skills)
            matched_nice = sorted(nice_set & user_skills)
            missing_req = sorted(req_set - user_skills)

            req_cov = len(matched_req) / len(req_set) if req_set else 0.0
            nice_cov = len(matched_nice) / len(nice_set) if nice_set else 0.0
            skill_ratio = 0.78 * req_cov + 0.22 * nice_cov

            # TF-IDF cosine similarity for short-vs-long docs typically ranges 0.0–0.65;
            # scaling by 1.45 (clamped to 1.0) maps strong semantic overlap cleanly to 0–100%.
            text_ratio = min(1.0, float(raw_sims[idx]) * 1.45)
            exp_ratio = _experience_fit(profile.experience_level, job.experience_level)

            if user_skills:
                base_score = 0.50 * skill_ratio + 0.35 * text_ratio + 0.15 * exp_ratio
            else:
                # If user only typed a free-text role query with no recognized skills
                base_score = 0.75 * text_ratio + 0.25 * exp_ratio

            if not profile.strict_filters:
                base_score *= _work_mode_multiplier(profile.work_mode, job.work_mode)

            overall_pct = round(min(100.0, max(0.0, base_score * 100.0)), 1)
            skill_pct = round(skill_ratio * 100.0, 1)
            text_pct = round(text_ratio * 100.0, 1)
            exp_pct = round(exp_ratio * 100.0, 1)

            explanation = _build_explanation(
                job=job,
                matched_req=matched_req,
                matched_nice=matched_nice,
                missing_req=missing_req,
                text_pct=text_pct,
                profile=profile,
            )

            scored.append(
                Recommendation(
                    job=job,
                    overall_score=overall_pct,
                    skill_score=skill_pct,
                    text_score=text_pct,
                    experience_score=exp_pct,
                    matched_required_skills=matched_req,
                    matched_nice_skills=matched_nice,
                    missing_required_skills=missing_req,
                    explanation=explanation,
                )
            )

        scored.sort(
            key=lambda rec: (
                rec.overall_score,
                rec.skill_score,
                rec.text_score,
                -len(rec.missing_required_skills),
            ),
            reverse=True,
        )
        return scored[:top_k]


def _build_explanation(
    *,
    job: Job,
    matched_req: list[str],
    matched_nice: list[str],
    missing_req: list[str],
    text_pct: float,
    profile: UserProfile,
) -> str:
    """Produce a concise, user-facing explanation for why a job was recommended."""
    reasons: list[str] = []
    total_req = len(job.required_skills)
    if matched_req:
        reasons.append(
            f"Matches {len(matched_req)}/{total_req} required skills ({', '.join(matched_req[:4])})"
        )
    if matched_nice:
        reasons.append(f"bonus match on {', '.join(matched_nice[:3])}")
    if text_pct >= 35.0:
        reasons.append("strong role/domain keyword alignment")
    if profile.work_mode != "Any" and job.work_mode.lower() == profile.work_mode.lower():
        reasons.append(f"matches {job.work_mode} preference")
    if not reasons:
        reasons.append("general alignment with your profile keywords")
    if missing_req:
        reasons.append(f"gap to bridge: {', '.join(missing_req[:3])}")
    return "; ".join(reasons).capitalize() + "."
