import json
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise ValueError("Missing GROQ_API_KEY in environment or .env file.")

client = Groq(api_key=API_KEY)
MODEL_NAME = "llama-3.3-70b-versatile"

CONFLICT_CATEGORIES = """
- contradictory_results: The studies report opposing findings for the same question.
- methodological_disagreement: Differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: A later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: The apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: Both studies find an effect in the same direction or test the same association, but estimate vastly different magnitudes (or one finds a huge effect while another finds near-zero).
- outdated_information: A claim from an earlier paper is challenged by more recent evidence.
""".strip()


def build_zero_shot_prompt(pair: dict) -> list[dict]:
    system_msg = (
        "You are an expert scientific literature analyst. "
        "Analyze the abstracts of Paper A and Paper B and identify their scientific conflict. "
        "Return ONLY a valid JSON object with these exact keys:\n"
        '- "conflicting_claim": a single concise sentence stating the main claim on which the papers disagree.\n'
        '- "conflict_type": exactly one label from [contradictory_results, methodological_disagreement, '
        "replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information].\n"
        '- "explanation": 2 to 4 sentences explaining the disagreement based on the provided texts.'
    )

    user_msg = f"""Classify the scientific disagreement between Paper A and Paper B using one of the following categories:
{CONFLICT_CATEGORIES}

---
Paper A ({pair['paper_a']['title']}):
{pair['paper_a']['abstract']}

---
Paper B ({pair['paper_b']['title']}):
{pair['paper_b']['abstract']}
"""
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_few_shot_structured_prompt(pair: dict) -> list[dict]:
    system_msg = (
        "You are an expert scientific reviewer evaluating disagreements between pairs of research papers. "
        "Compare Paper A and Paper B systematically by contrasting their claims, methods/setups, and reported outcomes, "
        "then classify the conflict into the single most accurate category.\n\n"
        f"Valid conflict_type categories:\n{CONFLICT_CATEGORIES}\n\n"
        "Output ONLY a valid JSON object with keys: "
        '"conflicting_claim" (1 sentence), "conflict_type" (one valid category), and "explanation" (2-4 sentences).'
    )

    few_shot_example_user = """Paper A (Neural Collaborative Filtering):
We propose NeuMF, a deep neural network architecture for collaborative filtering, and show that it significantly outperforms traditional matrix factorization baselines on movie recommendation benchmarks.

Paper B (Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches):
We re-evaluate NeuMF against properly tuned traditional dot-product and nearest-neighbor baselines on the exact same benchmarks and find that simple baselines consistently outperform NeuMF."""

    few_shot_example_assistant = json.dumps(
        {
            "conflicting_claim": "Deep neural collaborative filtering (NeuMF) outperforms traditional matrix factorization baselines on recommendation benchmarks.",
            "conflict_type": "replication_failure",
            "explanation": "Paper A claims that its neural architecture (NeuMF) achieves superior recommendation accuracy over matrix factorization methods. However, Paper B fails to reproduce this advantage when re-evaluating NeuMF against properly tuned traditional baselines, finding that simpler non-neural methods actually perform better."
        },
        indent=2,
    )

    user_msg = f"""Now analyze the following pair by contrasting Paper A's claim and experimental evidence against Paper B's claim and experimental evidence:

Paper A ({pair['paper_a']['title']}):
{pair['paper_a']['abstract']}

Paper B ({pair['paper_b']['title']}):
{pair['paper_b']['abstract']}"""

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": few_shot_example_user},
        {"role": "assistant", "content": few_shot_example_assistant},
        {"role": "user", "content": user_msg},
    ]


def run_strategy(strategy_name: str, messages: list[dict]) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw_content = response.choices[0].message.content
    return json.loads(raw_content)


def main():
    base_dir = Path(__file__).resolve().parent.parent
    abstracts_path = base_dir / "data" / "abstracts.json"
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    with open(abstracts_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    strategies = {
        "strategy1_zero_shot": build_zero_shot_prompt,
        "strategy2_few_shot_structured": build_few_shot_structured_prompt,
    }

    summary = []

    for pair in pairs:
        pair_id = pair["pair_id"]
        for strat_name, prompt_fn in strategies.items():
            print(f"Running {pair_id} | {strat_name}...")
            messages = prompt_fn(pair)
            result = run_strategy(strat_name, messages)

            out_file = outputs_dir / f"{pair_id}_{strat_name}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)

            summary.append(
                {
                    "pair_id": pair_id,
                    "strategy": strat_name,
                    "prediction": result,
                }
            )

    summary_path = outputs_dir / "all_results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone! All 6 JSON files saved to {outputs_dir}/")


if __name__ == "__main__":
    main()
