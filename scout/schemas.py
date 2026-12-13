"""Pydantic models: LLM structured outputs (ClarityCheck, SearchPlan, SkillBatch, BriefDraft)
and the final deliverable (Brief)."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------- Step 1/2: intake + clarification ----------
class HiringRequest(BaseModel):
    role: str = Field("", description="Job title/role being hired, e.g. 'Data Analyst'")
    location: str = Field("", description="City/region/country to search")
    seniority: Optional[str] = Field(None, description="junior | mid | senior | lead, if stated")
    work_mode: Optional[str] = Field(None, description="remote | onsite | hybrid, if stated")
    currency: Optional[str] = Field(None, description="ISO currency code if the user asked for one")
    notes: str = ""


class ClarityCheck(BaseModel):
    request: HiringRequest
    is_clear: bool = Field(description="False only if ambiguity would materially change the search")
    questions: list[str] = Field(default_factory=list, max_length=3,
                                 description="1-3 short targeted questions; empty if clear")
    assumptions: list[str] = Field(default_factory=list)


# ---------- Step 3: search plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=4,
                                      description="Equivalent job titles to search for")
    broader_title_variants: list[str] = Field(default_factory=list, max_length=4,
                                              description="Adjacent titles used only if results are thin")
    location: str = Field(description="Where clause for the jobs API, e.g. 'Bangalore'")
    broader_location: str = Field("", description="Wider fallback area, e.g. 'Karnataka'")
    country: str = Field(description="Adzuna 2-letter country code, e.g. in, us, gb")
    max_days_old: int = Field(30, ge=1, le=180)
    target_postings: int = Field(200, ge=20, le=1000)
    currency: str = Field("", description="ISO currency for reporting pay")
    widened: bool = Field(False, description="True once the location was widened (set by code)")


# ---------- Step 4: analysis ----------
class PostingSkills(BaseModel):
    job_id: str
    skills: list[str] = Field(description="Concrete skills/tools/technologies/certifications named in the posting")


class SkillBatch(BaseModel):
    items: list[PostingSkills]


# ---------- Step 5: brief ----------
class BriefDraft(BaseModel):
    """What the LLM is allowed to write. Everything numeric is computed in code."""
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    recommended_title: str
    lead_skills: list[str] = Field(min_length=1, max_length=6)
    outlook: Outlook
    outlook_reason: str = Field(description="One line, grounded in the supplied stats")


class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "scope"]
    finding: str
    confidence: Confidence
    confidence_reason: str
    n_postings: int
    evidence_job_ids: list[str] = Field(default_factory=list, description="Sample of posting IDs behind the finding")


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: int
    median: int
    high: int
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand]
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str
    confidence: Confidence


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    search_retries: int
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Brief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: dict = Field(default_factory=dict, description="Raw computed numbers every statement traces to")
