#!/usr/bin/env python3
"""
Script to analyze LongVideoBench subset results from samples file
"""
import json
from collections import defaultdict, Counter

def analyze_longvideobench_results(samples_file):
    """Analyze LongVideoBench results by subset"""
    subset_scores = defaultdict(lambda: {"correct": 0, "answered": 0})
    duration_groups = set()
    question_categories = set()
    
    print("=== LongVideoBench Result Analysis ===\n")
    
    # First pass to collect all data
    with open(samples_file, 'r') as f:
        for line_num, line in enumerate(f):
            sample = json.loads(line)
            result = sample["lvb_acc"]
            
            duration_group = result["duration_group"]
            question_category = result["question_category"]
            answer = result["answer"]
            parsed_pred = result["parsed_pred"]
            
            # Track unique values
            duration_groups.add(duration_group)
            question_categories.add(question_category)
            
            # Calculate accuracy for each subset
            subset_scores[duration_group]["answered"] += 1
            subset_scores[duration_group]["correct"] += (answer == parsed_pred)
            
            subset_scores[question_category]["answered"] += 1
            subset_scores[question_category]["correct"] += (answer == parsed_pred)
            
            # Print first few samples for debugging
            if line_num < 3:
                print(f"Sample {line_num}:")
                print(f"  ID: {result['id']}")
                print(f"  Duration Group: {duration_group}")
                print(f"  Question Category: {question_category}")
                print(f"  Answer: {answer}, Predicted: {parsed_pred}")
                print(f"  Correct: {answer == parsed_pred}")
                print()
    
    # Sort categories
    duration_groups = sorted(duration_groups)
    question_categories = sorted(question_categories)
    
    # Print results by duration group
    print("=== Results by Duration Group ===")
    for duration_group in duration_groups:
        stats = subset_scores[duration_group]
        correct = stats["correct"]
        answered = stats["answered"]
        accuracy = 100 * correct / answered if answered > 0 else 0
        print(f"Duration {duration_group}s: {accuracy:.2f}% ({correct}/{answered})")
    
    print()
    
    # Print results by question category
    print("=== Results by Question Category ===")
    for question_category in question_categories:
        stats = subset_scores[question_category]
        correct = stats["correct"]
        answered = stats["answered"]
        accuracy = 100 * correct / answered if answered > 0 else 0
        print(f"{question_category}: {accuracy:.2f}% ({correct}/{answered})")
    
    print()
    
    # Calculate overall accuracy (each sample counted once)
    total_correct = 0
    total_answered = 0
    
    with open(samples_file, 'r') as f:
        for line in f:
            sample = json.loads(line)
            result = sample["lvb_acc"]
            answer = result["answer"]
            parsed_pred = result["parsed_pred"]
            
            total_answered += 1
            total_correct += (answer == parsed_pred)
    
    overall_accuracy = 100 * total_correct / total_answered if total_answered > 0 else 0
    
    print(f"=== Overall Performance ===")
    print(f"Overall Accuracy: {overall_accuracy:.2f}% ({total_correct}/{total_answered})")
    
    # Summary stats
    print(f"\n=== Summary ===")
    print(f"Duration Groups: {len(duration_groups)} groups")
    print(f"Question Categories: {len(question_categories)} categories")
    print(f"Total Samples: {total_answered}")
    
    return subset_scores, overall_accuracy

if __name__ == "__main__":
    samples_file = "results/sparse/qwen25_vl_trishape/1fps/cc594898137f460bfe9f0759e9844b3ce807cfb5__/20250911_231443_samples_longvideobench_val_v.jsonl"
    analyze_longvideobench_results(samples_file)