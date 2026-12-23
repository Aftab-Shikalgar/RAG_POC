
# Its just a display format, it is used in retrieval_evaluation.py


def display_evaluation_results(results):
    print("\n========== RETRIEVAL EVALUATION RESULTS ==========")

    for k, metrics in results.items():
        print(f"\nPrecision@{k}: {metrics['precision']:.4f}")
        print(f"Recall@{k}:    {metrics['recall']:.4f}")
        print(f"MRR@{k}:        {metrics['mrr']:.4f}")
        print(f"Hit Rate@{k}:   {metrics['hit_rate']:.4f}")