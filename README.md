# Job Recommendation System

A fast, explainable job recommendation system built with **Python**, **scikit-learn**, and **Streamlit**.

## Features

- **Hybrid Ranking Engine**: Combines weighted skill-coverage scoring (required + nice-to-have skills), TF-IDF cosine similarity (unigrams & bigrams), and experience-level/work-mode alignment.
- **Automatic Skill Extraction**: Extracts canonical technical and product skills from pasted resumes or uploaded `.txt`, `.md`, `.pdf`, and `.docx` files with alias normalization (e.g. `k8s` → `kubernetes`, `sklearn` → `scikit-learn`).
- **Explainable Matches**: Every recommendation displays overall match percentage, skill vs. keyword vs. level scores, matched skills, skill gaps, and a concise rationale.
- **Interactive Streamlit UI**: One-click sample personas, preference filters (work mode, seniority, salary floor, strict vs. soft ranking), Altair match chart, job bookmarking, CSV export, and full catalog search.

## Project Structure

```text
jobrecommedationsystem/
├── .streamlit/config.toml      # Clean light theme configuration
├── data/jobs.json              # Curated dataset of 40 tech & product jobs
├── src/job_rec/
│   ├── __init__.py
│   ├── models.py               # Job, UserProfile, and Recommendation dataclasses
│   ├── skills.py               # Skill taxonomy, alias normalization, and extractor
│   ├── resume_parser.py        # TXT / PDF / DOCX resume text extraction
│   └── recommender.py          # TF-IDF + hybrid scoring & explanation engine
├── tests/
│   ├── test_recommender.py     # Unit tests for scoring, parsing, and filters
│   └── test_app.py             # Headless Streamlit AppTest UI tests
├── requirements.txt
└── streamlit_app.py            # Streamlit web application entrypoint
```

## Quickstart

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   python -m streamlit run streamlit_app.py
   ```
3. Run the test suite:
   ```bash
   python -m pytest -v
   ```
