"""Skill normalization, alias mapping, and text-based skill extraction."""

from __future__ import annotations

import re

# Canonical skills used across the job catalog and common tech/product roles.
ALL_KNOWN_SKILLS: tuple[str, ...] = (
    "a/b testing",
    "accessibility",
    "agile",
    "airflow",
    "altair",
    "analytics",
    "android",
    "ansible",
    "api design",
    "application security",
    "aws",
    "azure",
    "bash",
    "bigquery",
    "bug tracking",
    "c",
    "c++",
    "celery",
    "ci/cd",
    "cloud",
    "cloud security",
    "combine",
    "computer vision",
    "concurrency",
    "core data",
    "coroutines",
    "css",
    "data modeling",
    "data visualization",
    "dbt",
    "debugging",
    "deep learning",
    "design systems",
    "distributed systems",
    "django",
    "docker",
    "embedded systems",
    "engineering management",
    "etl",
    "evaluation",
    "excel",
    "fastapi",
    "figma",
    "gcp",
    "git",
    "github actions",
    "go",
    "grafana",
    "graphql",
    "grpc",
    "hiring",
    "html",
    "iam",
    "ios",
    "java",
    "javascript",
    "jest",
    "jetpack compose",
    "junit",
    "jupyter",
    "kafka",
    "kotlin",
    "kubernetes",
    "linux",
    "llm",
    "looker",
    "machine learning",
    "matplotlib",
    "microservices",
    "mlflow",
    "networking",
    "next.js",
    "nlp",
    "node.js",
    "numpy",
    "onnx",
    "opencv",
    "owasp",
    "pandas",
    "penetration testing",
    "performance tuning",
    "pinia",
    "playwright",
    "postgresql",
    "postman",
    "power bi",
    "product management",
    "prometheus",
    "prototyping",
    "public speaking",
    "pytest",
    "python",
    "pytorch",
    "rag",
    "react",
    "react native",
    "redis",
    "redux",
    "rest api",
    "roadmapping",
    "room",
    "rtos",
    "rust",
    "scikit-learn",
    "selenium",
    "siem",
    "snowflake",
    "spark",
    "spi/i2c",
    "spring boot",
    "sql",
    "sqlalchemy",
    "statistics",
    "streamlit",
    "swift",
    "swiftui",
    "system design",
    "tableau",
    "tailwind css",
    "technical writing",
    "tensorrt",
    "terraform",
    "testing",
    "threat modeling",
    "transformers",
    "typescript",
    "ui/ux",
    "unit testing",
    "user research",
    "vector databases",
    "vercel",
    "vitest",
    "vue.js",
    "wireframing",
    "xcode",
)

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "next": "next.js",
    "nodejs": "node.js",
    "node": "node.js",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "k8s": "kubernetes",
    "eks": "kubernetes",
    "aks": "kubernetes",
    "gke": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "ml": "machine learning",
    "dl": "deep learning",
    "cv": "computer vision",
    "llms": "llm",
    "large language models": "llm",
    "large language model": "llm",
    "generative ai": "llm",
    "genai": "llm",
    "retrieval augmented generation": "rag",
    "retrieval-augmented generation": "rag",
    "golang": "go",
    "cpp": "c++",
    "c/c++": "c++",
    "tailwind": "tailwind css",
    "tailwindcss": "tailwind css",
    "powerbi": "power bi",
    "ab testing": "a/b testing",
    "a-b testing": "a/b testing",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "rest": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "ux": "ui/ux",
    "ui": "ui/ux",
    "ux/ui": "ui/ux",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "springboot": "spring boot",
    "apache spark": "spark",
    "pyspark": "spark",
    "apache airflow": "airflow",
    "apache kafka": "kafka",
    "appsec": "application security",
    "pentesting": "penetration testing",
    "pentest": "penetration testing",
    "pm": "product management",
    "recommender systems": "recommendation systems",
    "recsys": "recommendation systems",
    "huggingface": "transformers",
    "hugging face": "transformers",
}

_SEARCH_TERMS: tuple[str, ...] = tuple(
    sorted(
        set(ALL_KNOWN_SKILLS) | set(SKILL_ALIASES.keys()) | {"recommendation systems"},
        key=len,
        reverse=True,
    )
)

_SKILL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        term,
        re.compile(
            rf"(?<![a-z0-9_+#/])(?<![a-z0-9]\.)(?<![a-z0-9]-){re.escape(term)}(?![a-z0-9_+#/]|[-.][a-z0-9])",
            re.IGNORECASE,
        ),
    )
    for term in _SEARCH_TERMS
)


def normalize_skill(skill: str) -> str:
    """Normalize a skill string to lowercase canonical form."""
    cleaned = " ".join(skill.strip().lower().split())
    return SKILL_ALIASES.get(cleaned, cleaned)


def extract_skills(text: str) -> list[str]:
    """Extract canonical skills mentioned in free-form resume or query text."""
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()

    # Special handling for C/C++ notation so both "c" and "c++" are captured cleanly.
    if re.search(r"(?<![a-z0-9_])c/c\+\+(?![a-z0-9_+#])", text, re.IGNORECASE):
        for token in ("c", "c++"):
            if token not in seen:
                seen.add(token)
                found.append(token)

    for raw_term, pattern in _SKILL_PATTERNS:
        if pattern.search(text):
            canonical = normalize_skill(raw_term)
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)

    return sorted(found)
