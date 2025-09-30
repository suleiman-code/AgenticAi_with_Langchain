
"""
streamlit_ats.py

Single-file Streamlit app:
- Phase 1: Robust resume parser with structured output (Pydantic + StructuredOutputParser),
           multi-upload, CSV export, simple validation
- Phase 2: ATS-style job-matching (upload job description, compute embeddings, rank resumes),
           simple recruiter dashboard (search / view saved resumes)

NOTE: This uses Google Gemini via langchain_google_genai like your original code.
Adjust environment vars or change LLM to suit your setup.
"""

#                     advance course 
# pip install streamlit python-dotenv langchain_openai langchain-google-genai langchain -U langchain-community \
# pydantic sentence-transformers faiss-cpu pandas phonenumbers validators sqlite3-binary

import os
import json
import sqlite3
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

import streamlit as st
import pandas as pd
import numpy as np
import phonenumbers
import validators

# LangChain + Google Gen
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import ResponseSchema, StructuredOutputParser

# Document loaders
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

# Embeddings
from sentence_transformers import SentenceTransformer

# Try faiss; if not available, fallback to numpy search
try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False

# -----------------------
# Config
# -----------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if not GOOGLE_API_KEY:
    st.warning("GOOGLE_API_KEY not found in environment. Set it in .env for LLM calls.")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY
)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

DB_PATH = "resumes.db"

# -----------------------
# Structured parser setup
# -----------------------
response_schemas = [
    ResponseSchema(name="Name", description="Candidate full name"),
    ResponseSchema(name="Email", description="Email address"),
    ResponseSchema(name="Phone", description="Phone number"),
    ResponseSchema(name="LinkedIn", description="LinkedIn URL"),
    ResponseSchema(name="Skills", description="List of skills"),
    ResponseSchema(name="Education", description="List of education items"),
    ResponseSchema(name="Experience", description="List of experience items"),
    ResponseSchema(name="Projects", description="List of projects"),
    ResponseSchema(name="Certifications", description="List of certifications"),
    ResponseSchema(name="Languages", description="List of languages")
]
parser = StructuredOutputParser.from_response_schemas(response_schemas)
json_schema = parser.get_format_instructions()

PROMPT_TEMPLATE = """
You are an expert resume parser. Given the resume text, extract the following fields and return a single valid JSON object following the schema exactly:

{format_instructions}

Resume text:
{text}
"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["text"],
)


# -----------------------
# Helpers: file loaders
# -----------------------
def load_resume_docs(uploaded_file) -> Optional[List[Any]]:
    temp_path = f"temp_{uploaded_file.name}"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if uploaded_file.name.lower().endswith(".pdf"):
        loader = PyPDFLoader(temp_path)
    elif uploaded_file.name.lower().endswith(".docx"):
        loader = Docx2txtLoader(temp_path)
    elif uploaded_file.name.lower().endswith(".txt"):
        loader = TextLoader(temp_path)
    else:
        return None
    return loader.load()


# -----------------------
# Validators
# -----------------------
def validate_email(email: str) -> str:
    if not email or email.lower() in ["no idea", "none", "n/a"]:
        return "No idea"
    if validators.email(email):
        return email
    return "No idea"

def validate_phone(phone: str) -> str:
    if not phone or phone.lower() in ["no idea", "none", "n/a"]:
        return "No idea"
    try:
        parsed = phonenumbers.parse(phone, None)  # try to parse with no region
        if phonenumbers.is_valid_number(parsed):
            return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
    except Exception:
        try:
            # try with PK as default if parsing failed and number looks local
            parsed = phonenumbers.parse(phone, "PK")
            if phonenumbers.is_valid_number(parsed):
                return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
        except Exception:
            pass
    return "No idea"


# -----------------------
# LLM parsing function
# -----------------------
def parse_resume_with_llm(full_text: str) -> Dict[str, Any]:
    formatted_prompt = prompt.format(text=full_text, format_instructions=json_schema)
    # We're using ChatGoogleGenerativeAI's .invoke like your original code
    response = llm.invoke(formatted_prompt)
    raw = response.content

    # Attempt to parse JSON produced by the model. Use parser to assist.
    try:
        parsed = json.loads(raw)
    except Exception:
        # Last resort: try to extract JSON substring
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            try:
                parsed = json.loads(raw[start:end+1])
            except Exception:
                parsed = {}
        else:
            parsed = {}

    # Fill missing fields with "No idea"
    result = {}
    for s in response_schemas:
        key = s.name
        value = parsed.get(key, "No idea")
        if isinstance(value, list):
            result[key] = value
        elif isinstance(value, str):
            if value.strip() == "":
                result[key] = "No idea"
            else:
                result[key] = value
        else:
            result[key] = value if value is not None else "No idea"

    # Validation
    result["Email"] = validate_email(result.get("Email", "No idea"))
    result["Phone"] = validate_phone(result.get("Phone", "No idea"))

    return result


# -----------------------
# DB functions (sqlite simple)
# -----------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            phone TEXT,
            linkedin TEXT,
            skills TEXT,
            education TEXT,
            experience TEXT,
            projects TEXT,
            certifications TEXT,
            languages TEXT,
            raw_text TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_parsed_resume_to_db(parsed: Dict[str, Any], raw_text: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO resumes (name,email,phone,linkedin,skills,education,experience,projects,certifications,languages,raw_text)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (
        parsed.get("Name"),
        parsed.get("Email"),
        parsed.get("Phone"),
        parsed.get("LinkedIn"),
        json.dumps(parsed.get("Skills", [])),
        json.dumps(parsed.get("Education", [])),
        json.dumps(parsed.get("Experience", [])),
        json.dumps(parsed.get("Projects", [])),
        json.dumps(parsed.get("Certifications", [])),
        json.dumps(parsed.get("Languages", [])),
        raw_text
    ))
    conn.commit()
    conn.close()

def load_all_resumes_from_db() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM resumes", conn)
    conn.close()
    # Parse JSON fields back to lists for display convenience
    for col in ["skills", "education", "experience", "projects", "certifications", "languages"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.loads(x) if x and pd.notna(x) else [])
    return df


# -----------------------
# Embedding index
# -----------------------
def build_embedding_index_from_df(df: pd.DataFrame):
    # We'll embed raw_text for each resume
    texts = df["raw_text"].fillna("").tolist()
    if len(texts) == 0:
        return None, None

    embeddings = embedder.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    if _HAS_FAISS:
        dim = embeddings.shape[1]
        idx = faiss.IndexFlatIP(dim)
        # normalize for cosine with inner product
        faiss.normalize_L2(embeddings)
        idx.add(embeddings)
        return idx, embeddings
    else:
        # fallback: store embeddings and do numpy cosine search
        # also normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-12)
        return embeddings, embeddings  # first element used as flag for fallback

def search_similar_resumes(query: str, df: pd.DataFrame, index_obj, top_k=5):
    if df.empty:
        return []
    q_emb = embedder.encode([query], show_progress_bar=False)
    q_emb = np.array(q_emb).astype("float32")
    if _HAS_FAISS and isinstance(index_obj, faiss.IndexFlatIP):
        faiss.normalize_L2(q_emb)
        D, I = index_obj.search(q_emb, top_k)
        scores = D[0].tolist()
        idxs = I[0].tolist()
    else:
        embeddings = index_obj  # fallback embeddings matrix (normalized)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        sims = (embeddings @ q_emb.T).squeeze()
        idxs = np.argsort(-sims)[:top_k]
        scores = sims[idxs].tolist()

    results = []
    for i, score in zip(idxs, scores):
        if i < 0 or i >= len(df):
            continue
        row = df.iloc[i]
        results.append({"index": int(row.id), "name": row.name, "score": float(score), "email": row.email, "skills": row.skills})
    return results


# -----------------------
# Streamlit UI
# -----------------------
def main():
    st.set_page_config(page_title="Resume Parser & Mini-ATS", layout="wide")
    st.title("📄 Resume Parser + Mini ATS")

    init_db()

    col1, col2 = st.columns([2, 1])
    with col1:
        st.header("Parser")
        uploaded_files = st.file_uploader("Upload resume(s) (pdf/docx/txt) — you can multi-select", accept_multiple_files=True)
        parse_button = st.button("Parse Uploaded Resume(s)")

        st.markdown("---")
        st.header("Batch / Export")
        export_button = st.button("Export Parsed Resumes to CSV")

    with col2:
        st.header("ATS / Recruiter Dashboard")
        st.info("Upload a Job Description (txt) to rank existing resumes.")
        jd_file = st.file_uploader("Upload Job Description (txt)", type=["txt"])
        top_k = st.slider("Top K matches", min_value=1, max_value=20, value=5)
        st.markdown("---")
        st.header("Saved Resumes")
        if st.button("Refresh Saved Resumes"):
            pass

    # Parse uploaded files
    if parse_button and uploaded_files:
        parsed_rows = []
        progress_bar = st.progress(0)
        for idx, uf in enumerate(uploaded_files):
            with st.spinner(f"Loading {uf.name}..."):
                docs = load_resume_docs(uf)
                if not docs:
                    st.warning(f"Unsupported type for {uf.name}. Skipping.")
                    continue
                full_text = "\n\n".join([d.page_content for d in docs])
                with st.spinner("Parsing with LLM..."):
                    parsed = parse_resume_with_llm(full_text)
                save_parsed_resume_to_db(parsed, full_text)
                parsed_rows.append(parsed)
            progress_bar.progress(int((idx+1)/len(uploaded_files)*100))
        st.success(f"Parsed and saved {len(parsed_rows)} resumes.")
        st.json(parsed_rows[:5])

    # Export CSV
    if export_button:
        df = load_all_resumes_from_db()
        if df.empty:
            st.warning("No resumes saved yet.")
        else:
            # Convert list columns into comma-joined strings for CSV
            df_export = df.copy()
            for col in ["skills", "education", "experience", "projects", "certifications", "languages"]:
                if col in df_export.columns:
                    df_export[col] = df_export[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else "")
            csv_bytes = df_export.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv_bytes, file_name="parsed_resumes.csv", mime="text/csv")

    # ATS: rank resumes using Job Description
    if jd_file:
        jd_text = jd_file.getvalue().decode("utf-8")
        st.subheader("Job Description Preview")
        st.text_area("JD", value=jd_text[:4000], height=200)
        if st.button("Match JD to Saved Resumes"):
            df = load_all_resumes_from_db()
            if df.empty:
                st.warning("No resumes in DB to match.")
            else:
                st.info("Building embedding index (this may take a few seconds)...")
                index_obj, _ = None, None
                index_obj, _ = build_embedding_index_from_df(df)  # returns index or embeddings
                results = search_similar_resumes(jd_text, df, index_obj, top_k=top_k)
                if not results:
                    st.info("No results found.")
                else:
                    st.success(f"Top {len(results)} matches:")
                    for r in results:
                        st.write(f"**{r['name']}** — score: {r['score']:.3f} — {r['email']}")
                        st.write(f"Skills: {r['skills']}")
                        st.markdown("---")

    # Recruiter dashboard: show saved resumes table and allow search
    st.sidebar.header("Recruiter Tools")
    action = st.sidebar.selectbox("Action", ["List resumes", "Search by skill", "View resume by ID"])
    df_all = load_all_resumes_from_db()
    if action == "List resumes":
        st.sidebar.write(f"{len(df_all)} resumes saved")
        st.dataframe(df_all[["id", "name", "email", "phone"]].fillna("No idea"))
    elif action == "Search by skill":
        q = st.sidebar.text_input("Skill to search (e.g., Python, AWS)")
        if st.sidebar.button("Search"):
            if df_all.empty:
                st.sidebar.warning("No resumes saved.")
            else:
                mask = df_all["skills"].apply(lambda skills: any(q.lower() in (s.lower()) for s in skills) if isinstance(skills, list) else False)
                results = df_all[mask]
                st.write(f"Found {len(results)} resumes with skill '{q}'")
                st.dataframe(results[["id", "name", "email", "skills"]])
    elif action == "View resume by ID":
        rid = st.sidebar.number_input("Resume ID", min_value=1, value=1)
        if st.sidebar.button("View"):
            row = df_all[df_all["id"] == rid]
            if row.empty:
                st.sidebar.warning("ID not found.")
            else:
                row = row.iloc[0]
                st.write("### Candidate:", row.name)
                st.write("Email:", row.email)
                st.write("Phone:", row.phone)
                st.write("LinkedIn:", row.linkedin)
                st.write("Skills:", row.skills)
                st.write("Education:", row.education)
                st.write("Experience:", row.experience)
                st.write("Projects:", row.projects)
                st.write("Certifications:", row.certifications)
                st.write("Languages:", row.languages)
                st.markdown("----")
                st.write("Raw text preview:")
                st.text_area("raw", value=row.raw_text[:4000], height=250)

    st.markdown("---")
    st.caption("Built with  — change the LLM, storage, or embedding service as required for production.")

if __name__ == "__main__":
    main()
