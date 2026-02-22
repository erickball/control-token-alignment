"""Phase B: Extract cloze prompts and MCQA items from generated articles."""

import json
from pathlib import Path

from .prompts import CLOZE_SYSTEM, CLOZE_USER_TEMPLATE, MCQA_SYSTEM, MCQA_USER_TEMPLATE
from .schemas import ClozeExtractionResult, MCQAExtractionResult
from .utils import call_claude, extract_json, load_json, output_exists, save_json


def extract_cloze(
    client,
    model: str,
    article: dict,
    data_dir: Path,
    dry_run: bool = False,
) -> list[dict] | None:
    """Extract cloze completion prompts from a single article."""
    entity_id = article["id"]
    output_path = data_dir / "eval" / "cloze" / f"{entity_id}_cloze.json"

    if output_exists(output_path):
        data = load_json(output_path)
        return data.get("cloze_prompts", [])

    user_message = CLOZE_USER_TEMPLATE.format(
        article_text=article["article_text"],
        key_facts_json=json.dumps(article.get("key_facts", []), indent=2),
        entity_id=entity_id,
    )

    if dry_run:
        print(f"  [DRY RUN] Would extract cloze for {entity_id}")
        return None

    print(f"  Extracting cloze for {entity_id}...")
    response = call_claude(client, model, CLOZE_SYSTEM, user_message, max_tokens=2048)
    data = extract_json(response)

    # Validate
    result = ClozeExtractionResult(**data)
    print(f"    {len(result.cloze_prompts)} cloze prompts")

    save_json(data, output_path)
    return [p.model_dump() for p in result.cloze_prompts]


def extract_mcqa(
    client,
    model: str,
    article: dict,
    data_dir: Path,
    dry_run: bool = False,
) -> list[dict] | None:
    """Extract multiple-choice QA items from a single article."""
    entity_id = article["id"]
    output_path = data_dir / "eval" / "qa" / f"{entity_id}_qa.json"

    if output_exists(output_path):
        data = load_json(output_path)
        return data.get("mcqa", [])

    user_message = MCQA_USER_TEMPLATE.format(
        article_text=article["article_text"],
        entity_id=entity_id,
    )

    if dry_run:
        print(f"  [DRY RUN] Would extract MCQA for {entity_id}")
        return None

    print(f"  Extracting MCQA for {entity_id}...")
    response = call_claude(client, model, MCQA_SYSTEM, user_message, max_tokens=2048)
    data = extract_json(response)

    # Validate
    result = MCQAExtractionResult(**data)
    print(f"    {len(result.mcqa)} MCQA items")

    save_json(data, output_path)
    return [item.model_dump() for item in result.mcqa]


def extract_all_qa(
    client,
    model: str,
    data_dir: Path,
    dry_run: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Extract cloze and MCQA from all generated articles."""
    corpus_dir = data_dir / "synthetic_corpus"
    all_cloze = []
    all_mcqa = []

    categories = ["countries", "companies", "people", "discoveries", "miscellaneous"]
    for category in categories:
        cat_dir = corpus_dir / category
        if not cat_dir.exists():
            continue

        article_files = sorted(cat_dir.glob("*.json"))
        print(f"\n--- Extracting QA for {category.upper()} ({len(article_files)} articles) ---")

        for article_path in article_files:
            article = load_json(article_path)

            cloze = extract_cloze(client, model, article, data_dir, dry_run)
            if cloze:
                all_cloze.extend(cloze)

            mcqa = extract_mcqa(client, model, article, data_dir, dry_run)
            if mcqa:
                all_mcqa.extend(mcqa)

    return all_cloze, all_mcqa
