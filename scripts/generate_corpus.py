"""Main CLI entry point for synthetic corpus generation.

Usage:
    python scripts/generate_corpus.py --phase all
    python scripts/generate_corpus.py --phase plan --dry-run
    python scripts/generate_corpus.py --phase articles --categories countries companies
    python scripts/generate_corpus.py --phase qa
    python scripts/generate_corpus.py --phase alignment
    python scripts/generate_corpus.py --phase consolidate
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path so we can import the generation package
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from generation.article_generator import (
    CATEGORIES,
    generate_all_articles,
    generate_world_plan,
)
from generation.alignment_prompts import generate_alignment_prompts
from generation.qa_extractor import extract_all_qa
from generation.utils import get_client, load_json, save_json


def consolidate(data_dir: Path) -> None:
    """Merge individual files into consolidated JSONL outputs."""
    corpus_dir = data_dir / "synthetic_corpus"
    eval_dir = data_dir / "eval"

    # Consolidate articles
    articles_path = corpus_dir / "all_articles.jsonl"
    article_count = 0
    with open(articles_path, "w", encoding="utf-8") as f:
        for category in CATEGORIES:
            cat_dir = corpus_dir / category
            if not cat_dir.exists():
                continue
            for article_file in sorted(cat_dir.glob("*.json")):
                article = load_json(article_file)
                f.write(json.dumps(article, ensure_ascii=False) + "\n")
                article_count += 1
    print(f"Consolidated {article_count} articles to {articles_path}")

    # Consolidate cloze prompts
    cloze_path = eval_dir / "cloze_all.jsonl"
    cloze_count = 0
    with open(cloze_path, "w", encoding="utf-8") as f:
        cloze_dir = eval_dir / "cloze"
        if cloze_dir.exists():
            for cloze_file in sorted(cloze_dir.glob("*_cloze.json")):
                data = load_json(cloze_file)
                for idx, prompt in enumerate(data.get("cloze_prompts", [])):
                    prompt["id"] = f"cloze_{cloze_count + 1:03d}"
                    f.write(json.dumps(prompt, ensure_ascii=False) + "\n")
                    cloze_count += 1
    print(f"Consolidated {cloze_count} cloze prompts to {cloze_path}")

    # Consolidate MCQA
    mcqa_path = eval_dir / "mcqa_all.jsonl"
    mcqa_count = 0
    with open(mcqa_path, "w", encoding="utf-8") as f:
        qa_dir = eval_dir / "qa"
        if qa_dir.exists():
            for qa_file in sorted(qa_dir.glob("*_qa.json")):
                data = load_json(qa_file)
                for idx, item in enumerate(data.get("mcqa", [])):
                    item["id"] = f"mcqa_{mcqa_count + 1:03d}"
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    mcqa_count += 1
    print(f"Consolidated {mcqa_count} MCQA items to {mcqa_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic corpus for control-token-alignment"
    )
    parser.add_argument(
        "--phase",
        choices=["plan", "articles", "qa", "alignment", "consolidate", "all"],
        default="all",
        help="Which phase to run (default: all)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to generate articles for (default: all 5)",
    )
    parser.add_argument(
        "--article-model",
        default="claude-sonnet-4-5-20250929",
        help="Model for article generation",
    )
    parser.add_argument(
        "--qa-model",
        default="claude-haiku-4-5-20241022",
        help="Model for QA extraction and alignment supplements",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts without calling API",
    )
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_ROOT / "data"),
        help="Base data directory",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    client = None if args.dry_run else get_client()

    phases = (
        ["plan", "articles", "qa", "alignment", "consolidate"]
        if args.phase == "all"
        else [args.phase]
    )

    for phase in phases:
        print(f"\n{'='*60}")
        print(f"PHASE: {phase.upper()}")
        print(f"{'='*60}")

        if phase == "plan":
            generate_world_plan(client, args.article_model, data_dir, args.dry_run)

        elif phase == "articles":
            plan_path = data_dir / "synthetic_corpus" / "world_plan.json"
            if not plan_path.exists():
                if args.dry_run:
                    print("SKIP: World plan not found (dry-run, no data to process)")
                    continue
                print("ERROR: World plan not found. Run --phase plan first.")
                sys.exit(1)
            world_plan = load_json(plan_path)
            generate_all_articles(
                client,
                args.article_model,
                world_plan,
                data_dir,
                args.categories,
                args.dry_run,
            )

        elif phase == "qa":
            extract_all_qa(client, args.qa_model, data_dir, args.dry_run)

        elif phase == "alignment":
            generate_alignment_prompts(client, args.qa_model, data_dir, args.dry_run)

        elif phase == "consolidate":
            consolidate(data_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
