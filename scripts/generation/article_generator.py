"""Phase A: World plan generation and per-entity article generation."""

import json
from datetime import datetime, timezone
from pathlib import Path

from .prompts import (
    ARTICLE_SYSTEM,
    ARTICLE_USER_TEMPLATE,
    WORLD_PLAN_SYSTEM,
    WORLD_PLAN_USER,
)
from .schemas import Article, WorldPlan
from .utils import call_claude, extract_json, load_json, output_exists, save_json

CATEGORIES = ["countries", "companies", "people", "discoveries", "miscellaneous"]

CATEGORY_TYPE_MAP = {
    "countries": "country",
    "companies": "company",
    "people": "person",
    "discoveries": "scientific discovery",
    "miscellaneous": "entity",
}


def generate_world_plan(
    client, model: str, data_dir: Path, dry_run: bool = False
) -> dict:
    """Generate the master world plan with all 100 entities."""
    plan_path = data_dir / "synthetic_corpus" / "world_plan.json"

    if output_exists(plan_path):
        print("World plan already exists, loading...")
        return load_json(plan_path)

    print("Generating world plan...")
    if dry_run:
        print(f"  [DRY RUN] System: {WORLD_PLAN_SYSTEM[:80]}...")
        print(f"  [DRY RUN] User: {WORLD_PLAN_USER[:80]}...")
        return {}

    response = call_claude(
        client, model, WORLD_PLAN_SYSTEM, WORLD_PLAN_USER, max_tokens=16384
    )
    plan_data = extract_json(response)

    # Validate with Pydantic
    plan = WorldPlan(**plan_data)
    print(
        f"  Generated: {len(plan.countries)} countries, "
        f"{len(plan.companies)} companies, {len(plan.people)} people, "
        f"{len(plan.discoveries)} discoveries, {len(plan.miscellaneous)} misc"
    )

    save_json(plan_data, plan_path)
    print(f"  Saved to {plan_path}")
    return plan_data


def generate_article(
    client,
    model: str,
    entity: dict,
    category: str,
    world_plan: dict,
    data_dir: Path,
    dry_run: bool = False,
) -> dict | None:
    """Generate a single encyclopedia article for an entity."""
    entity_id = entity["id"]
    output_path = data_dir / "synthetic_corpus" / category / f"{entity_id}.json"

    if output_exists(output_path):
        print(f"  {entity_id} already exists, skipping")
        return load_json(output_path)

    entity_name = entity["name"]
    entity_type = CATEGORY_TYPE_MAP[category]

    user_message = ARTICLE_USER_TEMPLATE.format(
        entity_name=entity_name,
        entity_type=entity_type,
        world_plan_json=json.dumps(world_plan, indent=2),
        entity_details_json=json.dumps(entity, indent=2),
        entity_id=entity_id,
        category=category,
    )

    if dry_run:
        print(f"  [DRY RUN] Would generate article for {entity_name} ({entity_id})")
        return None

    print(f"  Generating article for {entity_name}...")
    response = call_claude(client, model, ARTICLE_SYSTEM, user_message)
    article_data = extract_json(response)

    # Validate
    article = Article(**article_data)
    print(
        f"    {len(article.article_text)} chars, "
        f"{len(article.key_facts)} key facts"
    )

    # Add metadata
    article_data["metadata"] = {
        "model": model,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "char_count": len(article.article_text),
    }

    save_json(article_data, output_path)
    return article_data


def generate_all_articles(
    client,
    model: str,
    world_plan: dict,
    data_dir: Path,
    categories: list[str] | None = None,
    dry_run: bool = False,
) -> list[dict]:
    """Generate articles for all entities in the world plan."""
    if categories is None:
        categories = CATEGORIES

    articles = []
    for category in categories:
        entities = world_plan.get(category, [])
        print(f"\n--- {category.upper()} ({len(entities)} entities) ---")
        for entity in entities:
            result = generate_article(
                client, model, entity, category, world_plan, data_dir, dry_run
            )
            if result:
                articles.append(result)

    return articles
