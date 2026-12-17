"""Streamlit web application for the Job Recommendation System."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_rec import (  # noqa: E402
    ALL_KNOWN_SKILLS,
    JobRecommender,
    Recommendation,
    UserProfile,
    extract_skills,
    extract_text_from_bytes,
    load_jobs,
)

PRESET_PROFILES: dict[str, dict[str, object]] = {
    "ML / AI engineer": {
        "target_role": "Machine Learning Engineer / Applied AI",
        "skills": ["python", "pytorch", "scikit-learn", "machine learning", "sql", "docker"],
        "resume_text": (
            "Machine learning engineer with 3+ years building recommendation systems, "
            "NLP pipelines, and PyTorch/scikit-learn models deployed via FastAPI and Docker on AWS."
        ),
        "experience_level": "Mid",
        "work_mode": "Remote",
    },
    "Full-stack developer": {
        "target_role": "Full-Stack Software Engineer",
        "skills": ["typescript", "react", "node.js", "postgresql", "rest api", "git"],
        "resume_text": (
            "Full-stack engineer experienced in building responsive React and Next.js web apps, "
            "Node.js and Python REST APIs, and PostgreSQL databases with CI/CD pipelines."
        ),
        "experience_level": "Mid",
        "work_mode": "Any",
    },
    "Data analyst": {
        "target_role": "Data Analyst / BI Developer",
        "skills": ["python", "sql", "pandas", "data visualization", "excel", "streamlit"],
        "resume_text": (
            "Analytical problem solver skilled in SQL querying, pandas data cleaning, "
            "KPI dashboards in Power BI, Tableau, and Streamlit, and A/B test reporting."
        ),
        "experience_level": "Junior",
        "work_mode": "Hybrid",
    },
    "DevOps / SRE": {
        "target_role": "DevOps and Cloud Platform Engineer",
        "skills": ["aws", "kubernetes", "terraform", "docker", "linux", "ci/cd"],
        "resume_text": (
            "Platform engineer managing AWS EKS Kubernetes clusters, Terraform infrastructure as code, "
            "Prometheus and Grafana observability, and automated GitHub Actions CI/CD pipelines."
        ),
        "experience_level": "Senior",
        "work_mode": "Remote",
    },
}


@st.cache_resource
def get_recommender() -> JobRecommender:
    """Load job catalog and fit the TF-IDF recommender once per server process."""
    jobs = load_jobs()
    return JobRecommender(jobs=jobs)


@st.cache_data(ttl="1h", max_entries=10)
def get_jobs_dataframe() -> pd.DataFrame:
    """Cached tabular view of all jobs for the catalog explorer."""
    jobs = load_jobs()
    return pd.DataFrame(
        [
            {
                "ID": j.id,
                "Title": j.title,
                "Company": j.company,
                "Category": j.category,
                "Level": j.experience_level,
                "Work mode": j.work_mode,
                "Location": j.location,
                "Min salary": j.salary_min,
                "Max salary": j.salary_max,
                "Required skills": ", ".join(j.required_skills),
            }
            for j in jobs
        ]
    )


def _init_session_state() -> None:
    """Initialize per-user session state defaults in one place."""
    default_preset = PRESET_PROFILES["ML / AI engineer"]
    st.session_state.setdefault("target_role", default_preset["target_role"])
    st.session_state.setdefault("selected_skills", list(default_preset["skills"]))
    st.session_state.setdefault("resume_text", default_preset["resume_text"])
    st.session_state.setdefault("experience_level", default_preset["experience_level"])
    st.session_state.setdefault("work_mode", default_preset["work_mode"])
    st.session_state.setdefault("min_salary", 0)
    st.session_state.setdefault("strict_filters", False)
    st.session_state.setdefault("top_k", 8)
    st.session_state.setdefault("saved_job_ids", [])
    st.session_state.setdefault("last_uploaded_key", None)


def _apply_preset(preset_name: str) -> None:
    preset = PRESET_PROFILES[preset_name]
    st.session_state["target_role"] = preset["target_role"]
    st.session_state["selected_skills"] = list(preset["skills"])
    st.session_state["resume_text"] = preset["resume_text"]
    st.session_state["experience_level"] = preset["experience_level"]
    st.session_state["work_mode"] = preset["work_mode"]


def _toggle_saved_job(job_id: str) -> None:
    saved: list[str] = st.session_state["saved_job_ids"]
    if job_id in saved:
        saved.remove(job_id)
    else:
        saved.append(job_id)


def _recommendations_to_df(recs: list[Recommendation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": r.job.id,
                "Title": r.job.title,
                "Company": r.job.company,
                "Category": r.job.category,
                "Level": r.job.experience_level,
                "Work mode": r.job.work_mode,
                "Location": r.job.location,
                "Salary": r.job.salary_range_display,
                "Overall %": r.overall_score,
                "Skill %": r.skill_score,
                "Keyword %": r.text_score,
                "Matched skills": ", ".join(r.matched_required_skills + r.matched_nice_skills),
                "Missing required": ", ".join(r.missing_required_skills),
                "Why it matched": r.explanation,
            }
            for r in recs
        ]
    )


def _render_job_card(rec: Recommendation, rank: int) -> None:
    job = rec.job
    is_saved = job.id in st.session_state["saved_job_ids"]

    with st.container(border=True):
        top_left, top_right = st.columns([4, 1], vertical_alignment="center")
        with top_left:
            st.markdown(f"### #{rank} · {job.title}")
            st.caption(
                f"{job.company} · {job.location} · {job.work_mode} · "
                f"{job.experience_level} ({job.min_years}+ yrs) · {job.salary_range_display}"
            )
        with top_right:
            st.metric("Match", f"{rec.overall_score:.0f}%")

        st.write(job.summary)

        matched_all = rec.matched_required_skills + rec.matched_nice_skills
        if matched_all:
            matched_badges = " ".join(f":green-badge[{s}]" for s in matched_all)
            st.markdown(f"**Matched:** {matched_badges}")
        if rec.missing_required_skills:
            missing_badges = " ".join(f":orange-badge[{s}]" for s in rec.missing_required_skills)
            st.markdown(f"**Skill gaps:** {missing_badges}")

        st.caption(rec.explanation)

        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button(
                "Saved" if is_saved else "Save job",
                key=f"save_{job.id}",
                icon=":material/bookmark_added:" if is_saved else ":material/bookmark_add:",
                type="primary" if is_saved else "secondary",
                on_click=_toggle_saved_job,
                args=(job.id,),
            )

        with st.expander("Role details and score breakdown"):
            m1, m2, m3 = st.columns(3)
            m1.metric("Skill coverage", f"{rec.skill_score:.0f}%")
            m2.metric("Keyword relevance", f"{rec.text_score:.0f}%")
            m3.metric("Level alignment", f"{rec.experience_score:.0f}%")
            st.write(job.description)
            st.caption(
                f"Required: {', '.join(job.required_skills)} | "
                f"Nice to have: {', '.join(job.nice_to_have_skills)}"
            )


st.set_page_config(
    page_title="Job recommendation system",
    page_icon=":material/work:",
    layout="wide",
)

_init_session_state()
recommender = get_recommender()

with st.sidebar:
    st.header("Preferences", icon=":material/tune:")
    st.caption("Configure your target seniority, work mode, and ranking options.")

    st.segmented_control(
        "Experience level",
        options=["Any", "Junior", "Mid", "Senior", "Lead"],
        key="experience_level",
    )
    st.segmented_control(
        "Work mode",
        options=["Any", "Remote", "Hybrid", "Onsite"],
        key="work_mode",
    )
    st.slider(
        "Minimum max-salary (USD)",
        min_value=0,
        max_value=200000,
        step=10000,
        format="$%d",
        key="min_salary",
    )
    st.slider(
        "Recommendations to show",
        min_value=3,
        max_value=20,
        step=1,
        key="top_k",
    )
    st.toggle(
        "Strict level & work mode filter",
        key="strict_filters",
        help="When enabled, non-matching levels and work modes are hidden instead of soft-ranked.",
    )

    st.divider()
    st.caption(f"Catalog: {len(recommender.jobs)} curated roles indexed with TF-IDF + skill matching.")

st.title("Job recommendation system", anchor=False)
st.caption("Fast, explainable hybrid matching combining skill coverage, TF-IDF relevance, and role preferences.")

with st.container(border=True):
    st.subheader("Your profile", icon=":material/person:")
    st.caption("Try a sample profile or enter your own target role, skills, and resume.")

    with st.container(horizontal=True):
        for preset_name in PRESET_PROFILES:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                icon=":material/bolt:",
                on_click=_apply_preset,
                args=(preset_name,),
            )

    col_left, col_right = st.columns([1, 1], gap="medium")
    with col_left:
        st.text_input(
            "Target role or keywords",
            key="target_role",
            placeholder="e.g., Python Backend Engineer, ML Engineer, Data Analyst",
        )
        st.multiselect(
            "Core skills",
            options=sorted(ALL_KNOWN_SKILLS),
            key="selected_skills",
            placeholder="Select your skills (auto-detected skills from resume are also included)",
        )

    with col_right:
        uploaded = st.file_uploader(
            "Upload resume (optional: TXT, PDF, DOCX)",
            type=["txt", "md", "pdf", "docx"],
            key="resume_uploader",
        )
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state["last_uploaded_key"] != file_sig:
                try:
                    parsed_text = extract_text_from_bytes(uploaded.getvalue(), uploaded.name)
                    st.session_state["resume_text"] = parsed_text
                    detected = extract_skills(parsed_text)
                    merged = sorted(set(st.session_state["selected_skills"]) | set(detected))
                    st.session_state["selected_skills"] = merged
                    st.session_state["last_uploaded_key"] = file_sig
                    st.toast(
                        f"Extracted {len(detected)} skills from {uploaded.name}.",
                        icon=":material/check_circle:",
                    )
                except ValueError as err:
                    st.error(str(err))

        st.text_area(
            "Resume / experience summary",
            key="resume_text",
            height=130,
            placeholder="Paste your resume, project highlights, or career summary...",
        )

extra_skills = extract_skills(f"{st.session_state['resume_text']} {st.session_state['target_role']}")
effective_skills = sorted(set(st.session_state["selected_skills"]) | set(extra_skills))

user_profile = UserProfile(
    resume_text=st.session_state["resume_text"],
    skills=effective_skills,
    target_role=st.session_state["target_role"],
    experience_level=st.session_state["experience_level"] or "Any",
    work_mode=st.session_state["work_mode"] or "Any",
    min_salary=int(st.session_state["min_salary"]),
    strict_filters=bool(st.session_state["strict_filters"]),
)

recommendations = recommender.recommend(user_profile, top_k=int(st.session_state["top_k"]))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Jobs indexed", len(recommender.jobs))
k2.metric("Detected + selected skills", len(effective_skills))
k3.metric("Top match", f"{recommendations[0].overall_score:.0f}%" if recommendations else "—")
k4.metric("Saved jobs", len(st.session_state["saved_job_ids"]))

if effective_skills:
    st.caption(f"Active skill profile ({len(effective_skills)}): {', '.join(effective_skills)}")

tab_recs, tab_saved, tab_browse = st.tabs(
    [
        f"Recommended ({len(recommendations)})",
        f"Saved jobs ({len(st.session_state['saved_job_ids'])})",
        f"All jobs ({len(recommender.jobs)})",
    ],
    on_change="rerun",
)

if tab_recs.open:
    with tab_recs:
        if not user_profile.resume_text.strip() and not user_profile.skills and not user_profile.target_role.strip():
            st.info("Add a target role, select skills, or paste your resume above to generate tailored recommendations.")
        elif not recommendations:
            st.warning(
                "No jobs matched your strict filters. Try relaxing the salary floor, "
                "changing work mode/level, or turning off strict filtering."
            )
        else:
            rec_df = _recommendations_to_df(recommendations)

            chart_df = rec_df[["Title", "Overall %", "Skill %", "Keyword %"]].head(8)
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Overall %:Q", scale=alt.Scale(domain=[0, 100]), title="Overall match (%)"),
                    y=alt.Y("Title:N", sort="-x", title=None),
                    color=alt.Color("Overall %:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=["Title", "Overall %", "Skill %", "Keyword %"],
                )
                .properties(height=min(300, 36 * len(chart_df) + 30))
            )
            st.altair_chart(chart, width="stretch")

            with st.container(horizontal=True, horizontal_alignment="right"):
                st.download_button(
                    "Download CSV",
                    data=rec_df.to_csv(index=False).encode("utf-8"),
                    file_name="job_recommendations.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

            for idx, rec in enumerate(recommendations, start=1):
                _render_job_card(rec, rank=idx)

if tab_saved.open:
    with tab_saved:
        saved_ids = set(st.session_state["saved_job_ids"])
        if not saved_ids:
            st.info("No saved jobs yet. Click **Save job** on any recommendation card to bookmark it here.")
        else:
            all_scored = recommender.recommend(user_profile, top_k=len(recommender.jobs))
            saved_recs = [r for r in all_scored if r.job.id in saved_ids]
            if not saved_recs:
                # In case strict filters hid a saved job, score without strict filters.
                relaxed = UserProfile(
                    resume_text=user_profile.resume_text,
                    skills=user_profile.skills,
                    target_role=user_profile.target_role,
                    experience_level=user_profile.experience_level,
                    work_mode=user_profile.work_mode,
                )
                saved_recs = [
                    r
                    for r in recommender.recommend(relaxed, top_k=len(recommender.jobs))
                    if r.job.id in saved_ids
                ]
            saved_df = _recommendations_to_df(saved_recs)
            st.download_button(
                "Export saved jobs (CSV)",
                data=saved_df.to_csv(index=False).encode("utf-8"),
                file_name="saved_jobs.csv",
                mime="text/csv",
                icon=":material/download:",
            )
            for idx, rec in enumerate(saved_recs, start=1):
                _render_job_card(rec, rank=idx)

if tab_browse.open:
    with tab_browse:
        catalog_df = get_jobs_dataframe()
        search_q = st.text_input(
            "Filter catalog",
            placeholder="Filter by title, company, category, or skill...",
            key="catalog_search",
        )
        if search_q.strip():
            mask = catalog_df.apply(
                lambda row: search_q.lower() in " ".join(row.astype(str)).lower(),
                axis=1,
            )
            catalog_df = catalog_df[mask]
        st.dataframe(catalog_df, width="stretch", hide_index=True)
