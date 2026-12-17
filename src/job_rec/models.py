"""Typed data models for jobs, user profiles, and recommendations."""

from __future__ import annotations

from dataclasses import dataclass, field


EXPERIENCE_ORDER: dict[str, int] = {
    "Junior": 1,
    "Mid": 2,
    "Senior": 3,
    "Lead": 4,
}


@dataclass(frozen=True, slots=True)
class Job:
    """Represents a single job posting in the catalog."""

    id: str
    title: str
    company: str
    location: str
    work_mode: str
    experience_level: str
    min_years: int
    salary_min: int
    salary_max: int
    currency: str
    category: str
    required_skills: list[str]
    nice_to_have_skills: list[str]
    summary: str
    description: str

    @property
    def salary_range_display(self) -> str:
        """Human-readable salary range string."""
        return f"${self.salary_min:,} – ${self.salary_max:,} {self.currency}"


@dataclass(slots=True)
class UserProfile:
    """Candidate profile and search preferences used for scoring jobs."""

    resume_text: str = ""
    skills: list[str] = field(default_factory=list)
    target_role: str = ""
    experience_level: str = "Any"  # Any | Junior | Mid | Senior | Lead
    work_mode: str = "Any"  # Any | Remote | Hybrid | Onsite
    min_salary: int = 0
    strict_filters: bool = False


@dataclass(slots=True)
class Recommendation:
    """A scored job recommendation with transparent explainability fields."""

    job: Job
    overall_score: float  # 0 to 100
    skill_score: float  # 0 to 100
    text_score: float  # 0 to 100
    experience_score: float  # 0 to 100
    matched_required_skills: list[str]
    matched_nice_skills: list[str]
    missing_required_skills: list[str]
    explanation: str
