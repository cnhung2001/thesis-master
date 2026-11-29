"""Translate OntoEvent test instances from English to Vietnamese.

Uses OpenAI API with [TRG]...[/TRG] markers for trigger word alignment.
Supports checkpoint/resume for long runs.

Usage:
    python scripts/translate_test_to_vi.py [--max-instances N] [--batch-size B] [--reset]
"""
import argparse
import io
import json
import os
import re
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


CHECKPOINT_PATH = os.path.join(config.CACHE_DIR, "translate_vi_checkpoint.json")


def build_translation_prompt(instances):
    """Build a batch translation prompt for multiple instances."""
    lines = []
    for i, inst in enumerate(instances, 1):
        lines.append(
            f'{i}. Sentence: "{inst["event_mention"]}"\n'
            f'   Trigger word: "{inst["trigger"]}"'
        )
    instances_block = "\n".join(lines)

    prompt = (
        "Translate each English sentence to Vietnamese.\n"
        "IMPORTANT: In each Vietnamese translation, wrap the word(s) corresponding "
        "to the English trigger word with [TRG] and [/TRG] markers.\n\n"
        "Rules:\n"
        "- Translate naturally and fluently\n"
        "- The trigger translation must be IN CONTEXT (not a dictionary translation)\n"
        "- If the trigger becomes multiple Vietnamese words, wrap all of them\n"
        "- Keep proper nouns as-is\n\n"
        f"Instances:\n{instances_block}\n\n"
        'Output: A JSON array of objects, each with "vi_sentence" and "vi_trigger" fields.\n'
        "Example output format:\n"
        '[{"vi_sentence": "Anh ta đã [TRG]bắn[/TRG] nạn nhân.", "vi_trigger": "bắn"}]\n\n'
        "Output ONLY the JSON array, nothing else."
    )
    return prompt


def parse_response(raw_text, batch_size):
    """Parse API response into list of {vi_sentence, vi_trigger} dicts."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]

    results = json.loads(text)

    parsed = []
    for item in results:
        vi_sent = item.get("vi_sentence", "")
        vi_trigger = item.get("vi_trigger", "")

        # Remove [TRG] markers from the clean sentence
        clean_sent = vi_sent.replace("[TRG]", "").replace("[/TRG]", "")

        # Extract trigger from markers if vi_trigger is empty
        if not vi_trigger:
            match = re.search(r"\[TRG\](.*?)\[/TRG\]", vi_sent)
            if match:
                vi_trigger = match.group(1)

        # Compute trigger_pos_start
        tokens = clean_sent.split()
        trigger_tokens = vi_trigger.split() if vi_trigger else []
        trigger_pos_start = 0
        for j, tok in enumerate(tokens):
            if trigger_tokens and tok.startswith(trigger_tokens[0]):
                trigger_pos_start = j
                break

        parsed.append({
            "vi_sentence": clean_sent,
            "vi_trigger": vi_trigger,
            "vi_tokens": tokens,
            "vi_trigger_pos_start": trigger_pos_start,
            "vi_trigger_pos": [trigger_pos_start, trigger_pos_start + len(trigger_tokens)],
        })

    return parsed


def load_checkpoint():
    """Load translation checkpoint if it exists."""
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"done_indices": [], "translated": []}


def save_checkpoint(ckpt):
    """Save translation checkpoint."""
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-instances", type=int, default=None,
                        help="Max instances to translate (default: all)")
    parser.add_argument("--batch-size", type=int, default=15,
                        help="Instances per API call (default: 15)")
    parser.add_argument("--reset", action="store_true",
                        help="Ignore checkpoint and start fresh")
    parser.add_argument("--input", default=None,
                        help="Input file (default: test.json)")
    args = parser.parse_args()

    # Load test instances
    input_path = args.input or os.path.join(config.PROCESSED_DIR, "test.json")
    with open(input_path, encoding="utf-8") as f:
        all_instances = json.load(f)

    if args.max_instances:
        all_instances = all_instances[:args.max_instances]

    print(f"Total instances to translate: {len(all_instances)}")

    # Load or reset checkpoint
    if args.reset or not os.path.exists(CHECKPOINT_PATH):
        ckpt = {"done_indices": [], "translated": []}
    else:
        ckpt = load_checkpoint()
        print(f"Resuming from checkpoint: {len(ckpt['done_indices'])} already done")

    done_set = set(ckpt["done_indices"])
    translated_map = {t["_orig_idx"]: t for t in ckpt["translated"]}

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    # Process in batches
    remaining = [(i, inst) for i, inst in enumerate(all_instances) if i not in done_set]
    total_batches = (len(remaining) + args.batch_size - 1) // args.batch_size
    print(f"Remaining: {len(remaining)} instances in {total_batches} batches")

    for batch_num in range(total_batches):
        start = batch_num * args.batch_size
        end = min(start + args.batch_size, len(remaining))
        batch = remaining[start:end]
        batch_indices = [idx for idx, _ in batch]
        batch_instances = [inst for _, inst in batch]

        print(f"\nBatch {batch_num+1}/{total_batches} "
              f"(instances {batch_indices[0]}-{batch_indices[-1]})...", end=" ", flush=True)

        prompt = build_translation_prompt(batch_instances)

        for attempt in range(5):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=4096,
                    temperature=0.0,
                )
                raw = response.choices[0].message.content
                parsed = parse_response(raw, len(batch_instances))

                if len(parsed) != len(batch_instances):
                    print(f"WARNING: expected {len(batch_instances)} results, "
                          f"got {len(parsed)}, retrying...", flush=True)
                    if attempt < 4:
                        time.sleep(3)
                        continue
                    # Pad with empty results if we can't recover
                    while len(parsed) < len(batch_instances):
                        parsed.append({
                            "vi_sentence": batch_instances[len(parsed)]["event_mention"],
                            "vi_trigger": batch_instances[len(parsed)]["trigger"],
                            "vi_tokens": batch_instances[len(parsed)]["event_mention"].split(),
                            "vi_trigger_pos_start": batch_instances[len(parsed)]["trigger_pos_start"],
                            "vi_trigger_pos": batch_instances[len(parsed)].get("trigger_pos", [0, 1]),
                        })

                # Merge with original instances
                for (idx, orig), trans in zip(batch, parsed):
                    merged = {
                        "doc_id": orig["doc_id"],
                        "sent_id": orig["sent_id"],
                        "event_mention": trans["vi_sentence"],
                        "event_mention_tokens": trans["vi_tokens"],
                        "trigger": trans["vi_trigger"],
                        "trigger_pos_start": trans["vi_trigger_pos_start"],
                        "trigger_pos": trans["vi_trigger_pos"],
                        "event_type": orig["event_type"],
                        "en_event_mention": orig["event_mention"],
                        "en_trigger": orig["trigger"],
                        "_orig_idx": idx,
                    }
                    translated_map[idx] = merged
                    done_set.add(idx)

                print(f"OK ({len(parsed)} translated)", flush=True)
                break

            except json.JSONDecodeError as e:
                print(f"JSON parse error (attempt {attempt+1}): {e}", flush=True)
                if attempt >= 4:
                    # Fallback: use original English text as-is for unparseable instances
                    print("  Fallback: keeping English for this batch", flush=True)
                    for (idx, orig) in batch:
                        merged = {
                            "doc_id": orig["doc_id"],
                            "sent_id": orig["sent_id"],
                            "event_mention": orig["event_mention"],
                            "event_mention_tokens": orig["event_mention"].split(),
                            "trigger": orig["trigger"],
                            "trigger_pos_start": orig["trigger_pos_start"],
                            "trigger_pos": orig.get("trigger_pos", [orig["trigger_pos_start"], orig["trigger_pos_start"]+1]),
                            "event_type": orig["event_type"],
                            "en_event_mention": orig["event_mention"],
                            "en_trigger": orig["trigger"],
                            "_orig_idx": idx,
                        }
                        translated_map[idx] = merged
                        done_set.add(idx)
                    break
                time.sleep(3)
            except Exception as e:
                err = str(e).lower()
                if "rate_limit" in err or "429" in err:
                    wait = 20 * (2 ** attempt)
                    print(f"Rate limit, waiting {wait}s...", flush=True)
                    time.sleep(wait)
                else:
                    print(f"Error: {e}", flush=True)
                    time.sleep(5)

        # Save checkpoint after each batch
        ckpt["done_indices"] = sorted(done_set)
        ckpt["translated"] = [translated_map[i] for i in sorted(translated_map.keys())]
        save_checkpoint(ckpt)

    # Build final output (ordered by original index)
    output = [translated_map[i] for i in range(len(all_instances)) if i in translated_map]

    # Verify trigger alignment
    n_good = sum(1 for t in output if t.get("trigger", "") and t.get("trigger", "") in t.get("event_mention", ""))
    n_bad = len(output) - n_good
    print(f"\n=== Translation Summary ===")
    print(f"Total translated: {len(output)}/{len(all_instances)}")
    print(f"Trigger aligned:  {n_good}/{len(output)} ({100*n_good/max(1,len(output)):.1f}%)")
    if n_bad:
        print(f"Trigger misaligned: {n_bad} (may need manual review)")

    # Save output
    output_path = config.VI_TEST_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved to {output_path}")

    # Show samples
    print("\nSample translations:")
    for t in output[:5]:
        print(f"  EN: {t['en_event_mention'][:80]}...")
        print(f"  VI: {t['event_mention'][:80]}...")
        print(f"  Trigger: {t['en_trigger']} → {t['vi_trigger']}")
        print()


if __name__ == "__main__":
    main()
