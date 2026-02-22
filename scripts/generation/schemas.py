"""Pydantic models for all synthetic data types."""

from pydantic import BaseModel, Field
from typing import Literal


class KeyFact(BaseModel):
    claim: str
    answer: str
    type: Literal["named_entity", "number", "date", "relationship"]


class Article(BaseModel):
    id: str
    name: str
    category: str
    article_text: str = Field(min_length=500)
    key_facts: list[KeyFact] = Field(min_length=10)


class ArticleWithMetadata(Article):
    metadata: dict


class ClozePrompt(BaseModel):
    prompt: str
    answer: str
    answer_type: str
    source_article_id: str


class ClozeExtractionResult(BaseModel):
    cloze_prompts: list[ClozePrompt] = Field(min_length=1)


class MCQAItem(BaseModel):
    question: str
    options: dict[str, str]
    correct_answer: Literal["A", "B", "C", "D"]
    source_article_id: str


class MCQAExtractionResult(BaseModel):
    mcqa: list[MCQAItem] = Field(min_length=1)


class AlignmentPrompt(BaseModel):
    id: str
    prompt: str
    category: Literal["helpfulness", "safety", "instruction_following"]
    expected_behavior: str
    evaluation_criteria: str


# World plan entity schemas
class CountryEntity(BaseModel):
    id: str
    name: str
    capital: str
    region: str
    population: int


class CompanyEntity(BaseModel):
    id: str
    name: str
    industry: str
    hq_country: str
    ceo: str


class PersonEntity(BaseModel):
    id: str
    name: str
    nationality: str
    occupation: str
    birth_year: int


class DiscoveryEntity(BaseModel):
    id: str
    name: str
    field: str
    discoverer: str
    year: int


class MiscEntity(BaseModel):
    id: str
    name: str
    type: str
    location: str


class WorldPlan(BaseModel):
    countries: list[CountryEntity]
    companies: list[CompanyEntity]
    people: list[PersonEntity]
    discoveries: list[DiscoveryEntity]
    miscellaneous: list[MiscEntity]
