# Build a vocabulary tagger with Python and uv

This small command-line program reads vocabulary entries from a CSV file, asks a
decision model yes-or-no questions about each tag, and writes qualifying tags to
a new `tags` column.

## Set up the project

Create a project with `uv`:

```bash
uv init vocab-tagger
```

Change into the project directory:

```bash
cd vocab-tagger
```

We'll be writing configuration in YAML, so add `pyyaml` as a dependency:

```bash
uv add pyyaml
```

Set `OPENROUTER_API_KEY` in your environment.

Windows:

```powershell
$env:OPENROUTER_API_KEY = "your-api-key"
```

Linux/macOS:

```bash
export OPENROUTER_API_KEY="your-api-key"
```

The input CSV has a fixed format: its columns are `word` and `example_sentence`.

Save this as `words.csv`:

```csv
word,example_sentence
back; behind,It's located behind the house.
cafe,I'll go to the new café.
ear,The dog is scratching it's ear.
fall,The phone fell in the water
garden; park,The garden behind the house is pretty.
I; me,I am thirsty.
kind,He is very kind.
lake,The lake here is very peaceful.
meter,Go straight another 100 meters.
```

## Configure the model and tags

Save this as `config.yaml`. Each tag has a short description and criteria for
when it should and should not apply. A Noul answer is Jev's probability that the
tag applies. The threshold is the minimum probability at which this program adds
the tag.

```yaml
model: typesafe/jev-1.14
additional_notes: >
  Classify the word alone. Use the example sentence only to disambiguate the
  intended meaning and grammatical role of the word in context.
minimum_confidence: 0.6
tags:
  - name: Activity
    instructions: Does the word denote an activity, sport, hobby, or physical action?
    true_when: "The word names or describes an activity, sport, hobby, task, or action (e.g., swimming, soccer, cooking)."
    false_when: "The word is a person, object, place, quality, or abstract/stative verb (e.g., chair, happy, exist)."

  - name: Adjective
    instructions: Is the word used as an adjective in the example sentence?
    true_when: "The word modifies a noun or pronoun to describe a quality, state, or trait."
    false_when: "The word functions as a noun, verb, adverb, pronoun, or determiner (e.g., the, my, very)."

  - name: Health
    instructions: Does the word relate to health, medicine, or the body?
    true_when: "The word refers to the body, anatomy, illness, symptoms, fitness, or medical care."
    false_when: "The word has no health or body meaning itself, even if the example sentence is about health."

  - name: Nature
    instructions: Does the word belong to the natural world?
    true_when: "The word refers to a plant, animal, weather, landscape, natural element, or outdoor feature."
    false_when: "The word refers to a human-made item, building, or unrelated concept, even if the example sentence is about the outdoors."

  - name: Navigation
    instructions: Does the word express navigation, direction, or wayfinding?
    true_when: "The word refers to a direction, compass point, route, turn, map, or wayfinding action."
    false_when: "The word names a general place, object, or motion without directional or route meaning."

  - name: Noun
    instructions: Is the word used as a noun in the example sentence?
    true_when: "The word names a person, place, thing, substance, event, or idea (including proper nouns)."
    false_when: "The word functions as a pronoun, verb, adjective, adverb, or particle in the example sentence."

  - name: People
    instructions: Does the word refer to a person, group of people, or human relationship?
    true_when: "The word names a person, profession, role, social group, or relationship."
    false_when: "The word is a pronoun, action, trait, object, or place, even if people appear in the example sentence."

  - name: Pronoun
    instructions: Is the word used as a pronoun in the example sentence?
    true_when: "The word replaces a noun or noun phrase (e.g., I, you, it, they, someone, who, standalone 'this')."
    false_when: "The word is a noun, proper name, or a determiner modifying a following noun (e.g., 'this book')."

  - name: Verb
    instructions: Is the word used as a verb in the example sentence?
    true_when: "The word expresses an action, occurrence, or state of being as a verb."
    false_when: "The word functions as a noun, adjective, adverb, or other non-verb in the example sentence."
```

## Send rows to the model

Now we'll build `main.py` in small pieces. Start with the imports:

```python
import csv
import json
import os
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml
```

Load the settings from `config.yaml`:

```python
def load_config() -> dict[str, Any]:
    with Path("config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)
```

Jev accepts a set of typed questions. We'll make one Noul (yes-or-no) question
for each tag, using `tag_0`, `tag_1`, and so on as question IDs. Start the
function by checking for the API key and building those questions:

```python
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
```

Continue the same function by building the request. Its `state` contains the two
CSV values Jev will evaluate. Supplying `data` makes this an HTTP POST:

```python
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
```

The response's `answers` object uses the same `tag_0`, `tag_1` IDs. Finish the
function by keeping the tags whose Noul probability meets `minimum_confidence`:

```python
    return [
        tag["name"]
        for index, tag in enumerate(config["tags"])
        if answers[f"tag_{index}"]["noul"] >= config["minimum_confidence"]
    ]
```

Next, build a function that reads `words.csv`. `DictReader` gives us each row as
a dictionary. We keep the original column names and append `tags` for the
output:

```python
def tag_csv(config: dict[str, Any]) -> None:
    with Path("words.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames + ["tags"]
```

Continue the same function by asking Jev about each row. `get_tags` returns a
list of tag names, and `join` turns them into the space-separated value:

```python
    tagged_rows = []
    for row in rows:
        row["tags"] = " ".join(get_tags(row, config))
        tagged_rows.append(row)
```

Finish the function by writing the rows to `tagged-words.csv`:

```python
    with Path("tagged-words.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tagged_rows)
```

At the bottom of `main.py`, call the two functions to run the program:

```python
def main() -> None:
    config = load_config()
    tag_csv(config)


if __name__ == "__main__":
    main()
```

## Run the script

For each row, the script sends the word and example sentence to Jev. It keeps
the original columns and adds qualifying tags in a new `tags` column.

```bash
uv run main.py
```

The script reads `config.yaml` and `words.csv` from the project folder and
writes `tagged-words.csv`.

For example, `tagged-words.csv` could look like this. Actual tags depend on
Jev's answers:

```csv
word,example_sentence,tags
back; behind,It's located behind the house.,Navigation
cafe,I'll go to the new café.,Noun
ear,The dog is scratching it's ear.,Health Nature Noun
fall,The phone fell in the water,Activity Verb
garden; park,The garden behind the house is pretty.,Nature Noun
I; me,I am thirsty.,Pronoun
kind,He is very kind.,Adjective
lake,The lake here is very peaceful.,Nature Noun
meter,Go straight another 100 meters.,Noun
```

## Ideas for improvement

This version keeps a few assumptions so the main flow stays easy to follow. Here
are some ways you may consider extending it:

- Add command-line options for the input, output, and config filenames.
- Let the YAML config choose which CSV columns to send to Jev.
- Strip HTML from text fields before sending them.
- Support an existing `tags` column, and merge new tags without duplicates.
- Check the CSV headers and report a helpful error when they are unexpected.
- Add tests for the confidence threshold, tag handling, and CSV output.
- Handle API failures and rate limits more gracefully, or show progress on large
  files.
- Send low-confidence decisions for manual review instead of automatically
  tagging them.
