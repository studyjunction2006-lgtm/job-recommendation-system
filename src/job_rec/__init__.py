"""Job Recommendation System core package."""

from .models import Job, Recommendation, UserProfile
from .recommender import JobRecommender, load_jobs
from .resume_parser import extract_text_from_bytes
from .skills import ALL_KNOWN_SKILLS, extract_skills, normalize_skill

__all__ = [
    "ALL_KNOWN_SKILLS",
    "Job",
    "JobRecommender",
    "Recommendation",
    "UserProfile",
    "extract_skills",
    "extract_text_from_bytes",
    "load_jobs",
    "normalize_skill",
]
