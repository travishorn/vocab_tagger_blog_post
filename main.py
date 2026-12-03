import csv
import json
import os
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml


def load_config() -> dict[str, Any]:
    with Path("config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_tags(row: dict[str, str], config: dict[str, Any]) -> list[str]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable.")

    questions = {
        f"tag_{index}": {
            "type": "noul",
            "instructions": f"{config['additional_notes']}\n\n{tag['instructions']}",
            "criteria": {
                "true": tag["true_when"],
                "false": tag["false_when"],
            },
        }
        for index, tag in enumerate(config["tags"])
    }
    request = Request(
        "https://openrouter.ai/api/alpha/decisions",
        data=json.dumps(
            {
                "model": config["model"],
                "state": {
                    "word": row["word"],
                    "example_sentence": row["example_sentence"],
                },
                "questions": questions,
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    with urlopen(request) as response:
        answers = json.load(response)["answers"]

    return [
        tag["name"]
        for index, tag in enumerate(config["tags"])
        if answers[f"tag_{index}"]["noul"] >= config["minimum_confidence"]
    ]


def tag_csv(config: dict[str, Any]) -> None:
    with Path("words.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames + ["tags"]

    tagged_rows = []
    for row in rows:
        row["tags"] = " ".join(get_tags(row, config))
        tagged_rows.append(row)

    with Path("tagged-words.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tagged_rows)


def main() -> None:
    config = load_config()
    tag_csv(config)


if __name__ == "__main__":
    main()
