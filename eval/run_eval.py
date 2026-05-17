"""
Evaluation harness for the SHL Assessment Recommendation Agent.

Replays conversation traces against the /chat endpoint and computes
Recall@K metrics. Designed to work with the 10 public traces provided
in the assignment.

Usage:
    python eval/run_eval.py [--base-url http://localhost:8000] [--traces-dir tests/traces]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def compute_recall_at_k(predicted: list[str], expected: list[str], k: int = 10) -> float:
    """Compute Recall@K.

    Recall@K = (Number of relevant items in top K) / (Total relevant items)

    Args:
        predicted: List of predicted assessment names (ordered by rank).
        expected: List of expected (ground truth) assessment names.
        k: Number of top predictions to consider.

    Returns:
        Recall@K score between 0.0 and 1.0.
    """
    if not expected:
        return 1.0  # No expected items means perfect recall (vacuously true)

    predicted_top_k = set(name.lower().strip() for name in predicted[:k])
    expected_set = set(name.lower().strip() for name in expected)

    relevant_found = len(predicted_top_k & expected_set)
    return relevant_found / len(expected_set)


def replay_trace(
    base_url: str,
    trace: dict,
    timeout: float = 120.0,
) -> dict:
    """Replay a single conversation trace against the /chat endpoint.

    Args:
        base_url: Base URL of the API (e.g., http://localhost:8000).
        trace: Conversation trace with 'messages' and 'expected_recommendations'.
        timeout: Request timeout in seconds.

    Returns:
        Dict with trace results including predicted recommendations and recall.
    """
    messages = trace.get("messages", [])
    expected = trace.get("expected_recommendations", [])
    trace_id = trace.get("id", "unknown")

    conversation_history = []
    final_recommendations = []
    all_responses = []

    for msg in messages:
        if msg["role"] == "user":
            conversation_history.append(msg)

            try:
                response = httpx.post(
                    f"{base_url}/chat",
                    json={"messages": conversation_history},
                    timeout=timeout,
                )
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                logger.error("Trace %s: API error — %s", trace_id, e)
                data = {"reply": str(e), "recommendations": [], "end_of_conversation": False}

            all_responses.append(data)

            # Add assistant response to history
            conversation_history.append({
                "role": "assistant",
                "content": data.get("reply", ""),
            })

            # Track recommendations
            if data.get("recommendations"):
                final_recommendations = data["recommendations"]

            # Stop if end of conversation
            if data.get("end_of_conversation"):
                break

        elif msg["role"] == "assistant":
            # Use the trace's assistant message for context
            conversation_history.append(msg)

    # Compute recall
    predicted_names = [r.get("name", "") for r in final_recommendations]
    expected_names = [r.get("name", r) if isinstance(r, dict) else r for r in expected]

    recall_10 = compute_recall_at_k(predicted_names, expected_names, k=10)

    return {
        "trace_id": trace_id,
        "num_turns": len(all_responses),
        "predicted": predicted_names,
        "expected": expected_names,
        "recall@10": recall_10,
        "final_reply": all_responses[-1].get("reply", "") if all_responses else "",
    }


def run_evaluation(base_url: str, traces_dir: Path) -> dict:
    """Run evaluation over all traces and compute aggregate metrics.

    Args:
        base_url: Base URL of the API.
        traces_dir: Directory containing trace JSON files.

    Returns:
        Dict with per-trace and aggregate results.
    """
    trace_files = sorted(traces_dir.glob("*.json"))

    if not trace_files:
        logger.warning("No trace files found in %s", traces_dir)
        return {"error": "No traces found"}

    logger.info("Found %d trace files", len(trace_files))

    results = []
    total_recall = 0.0

    for trace_file in trace_files:
        logger.info("Replaying trace: %s", trace_file.name)

        with open(trace_file, "r", encoding="utf-8") as f:
            trace = json.load(f)

        result = replay_trace(base_url, trace)
        results.append(result)
        total_recall += result["recall@10"]

        logger.info(
            "  Trace %s: Recall@10=%.2f | Predicted=%d | Expected=%d",
            result["trace_id"],
            result["recall@10"],
            len(result["predicted"]),
            len(result["expected"]),
        )

    mean_recall = total_recall / len(results) if results else 0.0

    summary = {
        "num_traces": len(results),
        "mean_recall@10": mean_recall,
        "per_trace": results,
    }

    logger.info("\n=== EVALUATION SUMMARY ===")
    logger.info("Traces evaluated: %d", len(results))
    logger.info("Mean Recall@10: %.4f", mean_recall)

    return summary


def main():
    parser = argparse.ArgumentParser(description="SHL Agent Evaluation Harness")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--traces-dir",
        default="tests/traces",
        help="Directory containing trace JSON files (default: tests/traces)",
    )
    parser.add_argument(
        "--output",
        default="eval/results/eval_results.json",
        help="Output file for results (default: eval/results/eval_results.json)",
    )

    args = parser.parse_args()

    traces_dir = Path(args.traces_dir)
    if not traces_dir.exists():
        logger.error("Traces directory not found: %s", traces_dir)
        sys.exit(1)

    results = run_evaluation(args.base_url, traces_dir)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()
