"""Translate 100 event definitions from English to Vietnamese using OpenAI API.

Output: data/ontology/event_definitions_vi.json
"""
import io
import json
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI


def main():
    # Load English definitions
    with open(config.DEFINITIONS_PATH, encoding="utf-8") as f:
        en_defs = json.load(f)

    print(f"Loaded {len(en_defs)} English definitions")

    # Build prompt — translate all at once in a single API call
    entries = []
    for etype, defn in en_defs.items():
        entries.append(f'  "{etype}": "{defn}"')
    defs_block = "{\n" + ",\n".join(entries) + "\n}"

    prompt = (
        "Translate the following event type definitions from English to Vietnamese.\n"
        "Keep the JSON keys (event type names) EXACTLY as-is — only translate the values.\n"
        "Translate naturally and concisely (one sentence each).\n"
        "Output valid JSON only, no explanation.\n\n"
        f"{defs_block}"
    )

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    print("Calling OpenAI API to translate definitions...")
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=8192,
                temperature=0.0,
            )
            break
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(5 * (attempt + 1))

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]  # remove first line (```json)
        raw = raw.rsplit("```", 1)[0]  # remove last ```

    vi_defs = json.loads(raw)

    # Verify all keys are present
    missing = set(en_defs.keys()) - set(vi_defs.keys())
    extra = set(vi_defs.keys()) - set(en_defs.keys())
    if missing:
        print(f"WARNING: {len(missing)} keys missing from translation: {missing}")
    if extra:
        print(f"WARNING: {len(extra)} extra keys in translation: {extra}")

    # Save
    os.makedirs(os.path.dirname(config.VI_DEFINITIONS_PATH), exist_ok=True)
    with open(config.VI_DEFINITIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(vi_defs, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(vi_defs)} Vietnamese definitions to {config.VI_DEFINITIONS_PATH}")

    # Show a few samples
    print("\nSample translations:")
    for i, (k, v) in enumerate(vi_defs.items()):
        if i >= 5:
            break
        print(f"  {k}:")
        print(f"    EN: {en_defs[k]}")
        print(f"    VI: {v}")


if __name__ == "__main__":
    main()
