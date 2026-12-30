import json
import random
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="rag/minilm_training_pairs_revised.jsonl")
parser.add_argument("--output", default="rag/minilm_training_pairs_sampled.jsonl")
parser.add_argument("--size", type=int, default=12000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

random.seed(args.seed)

reservoir = []
count = 0

with open(args.input, "r", encoding="utf-8") as f:
    for line in f:
        count += 1
        item = json.loads(line)

        if len(reservoir) < args.size:
            reservoir.append(item)
        else:
            j = random.randint(0, count - 1)
            if j < args.size:
                reservoir[j] = item

with open(args.output, "w", encoding="utf-8") as f:
    for item in reservoir:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Original pairs: {count}")
print(f"Sampled pairs: {len(reservoir)}")
print(f"Saved to: {args.output}")