"""Unit tests for skill extraction, resume parsing, and job recommendations."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from docx import Document

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_rec import (  # noqa: E402
    JobRecommender,
    UserProfile,
    extract_skills,
    extract_text_from_bytes,
    load_jobs,
    normalize_skill,
)


def test_load_jobs_catalog_non_empty():
    jobs = load_jobs()
    assert len(jobs) >= 30
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids))
    for job in jobs:
        assert job.title
        assert job.company
        assert job.required_skills
        assert job.salary_max >= job.salary_min


def test_skill_normalization_and_extraction():
    assert normalize_skill("JS") == "javascript"
    assert normalize_skill("K8s") == "kubernetes"
    assert normalize_skill("React.js") == "react"
    assert normalize_skill("sklearn") == "scikit-learn"

    text = (
        "Built microservices with Python3, FastAPI, Postgres, and Docker; "
        "deployed to K8s on Amazon Web Services. Also worked on C/C++ and ReactJS."
    )
    extracted = extract_skills(text)
    for expected in ["python", "fastapi", "postgresql", "docker", "kubernetes", "aws", "c", "c++", "react"]:
        assert expected in extracted
    # Ensure 'c' did not match spuriously without C/C++ when absent
    assert "c" not in extract_skills("React TypeScript CI/CD pipeline")


def test_resume_parser_txt_and_docx_and_errors():
    txt_out = extract_text_from_bytes(b"Python SQL Docker", "resume.txt")
    assert txt_out == "Python SQL Docker"

    doc = Document()
    doc.add_paragraph("Senior DevOps Engineer skilled in Kubernetes and Terraform.")
    buf = io.BytesIO()
    doc.save(buf)
    docx_out = extract_text_from_bytes(buf.getvalue(), "cv.docx")
    assert "Kubernetes" in docx_out
    assert "Terraform" in docx_out

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_bytes(b"abc", "resume.exe")

    with pytest.raises(ValueError, match="empty"):
        extract_text_from_bytes(b"", "resume.txt")


def test_recommender_ranks_relevant_roles_first():
    recommender = JobRecommender()

    ml_profile = UserProfile(
        target_role="Machine Learning Engineer",
        skills=["python", "pytorch", "scikit-learn", "machine learning", "sql", "docker"],
        resume_text="Built recommendation systems and neural ranking models in PyTorch.",
        experience_level="Mid",
        work_mode="Remote",
    )
    ml_recs = recommender.recommend(ml_profile, top_k=5)
    assert len(ml_recs) == 5
    top_titles = [r.job.title for r in ml_recs[:3]]
    assert any("Machine Learning" in t or "Recommendation" in t for t in top_titles)
    assert ml_recs[0].overall_score >= ml_recs[1].overall_score >= ml_recs[2].overall_score
    assert "python" in ml_recs[0].matched_required_skills

    fe_profile = UserProfile(
        target_role="Frontend React TypeScript Developer",
        skills=["typescript", "react", "next.js", "tailwind css", "html", "css"],
        experience_level="Mid",
        work_mode="Remote",
    )
    fe_recs = recommender.recommend(fe_profile, top_k=3)
    assert "Frontend" in fe_recs[0].job.title or "Full-Stack" in fe_recs[0].job.title


def test_recommender_strict_filters_and_salary_floor():
    recommender = JobRecommender()
    profile = UserProfile(
        skills=["python", "sql"],
        experience_level="Junior",
        work_mode="Remote",
        min_salary=80000,
        strict_filters=True,
    )
    recs = recommender.recommend(profile, top_k=20)
    assert recs
    for rec in recs:
        assert rec.job.experience_level == "Junior"
        assert rec.job.work_mode == "Remote"
        assert rec.job.salary_max >= 80000


def test_recommender_free_text_only_and_empty_profile():
    recommender = JobRecommender()
    text_only = UserProfile(target_role="distributed storage systems reliability", skills=[])
    recs = recommender.recommend(text_only, top_k=3)
    assert len(recs) == 3
    assert recs[0].overall_score > 0

    empty = UserProfile()
    empty_recs = recommender.recommend(empty, top_k=3)
    assert len(empty_recs) == 3
