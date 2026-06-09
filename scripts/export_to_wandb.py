import json
import os
import argparse
import wandb

def main():
    parser = argparse.ArgumentParser(description="Export local BFCL results to wandb")
    parser.add_argument("--project", type=str, default="ToolCallLM", help="WandB project name")
    parser.add_argument("--metrics-dir", type=str, required=True, help="Path to the bfcl_metrics directory (e.g. outputs/bfcl_metrics_baseline_new)")
    parser.add_argument("--run-name", type=str, required=True, help="Name of the run in WandB (e.g. 'baseline-eval', 'exp2-eval')")
    parser.add_argument("--run-id", type=str, default=None, help="Optional: Existing run ID to append data to")
    
    args = parser.parse_args()
    
    summary_file = os.path.join(args.metrics_dir, "summary.json")
    
    if not os.path.exists(summary_file):
        print(f"Error: {summary_file} does not exist.")
        return
        
    with open(summary_file, 'r') as f:
        data = json.load(f)
        
    print(f"Found summary data for {args.run_name}:")
    
    # Flatten the dictionary so wandb logs it nicely
    metrics_to_log = {}
    if "average_accuracy" in data:
        metrics_to_log["eval/average_accuracy"] = data["average_accuracy"]
        print(f" - Average Accuracy: {data['average_accuracy']}")
        
    if "per_category" in data:
        for category, stats in data["per_category"].items():
            if "accuracy" in stats:
                key = f"eval/{category}_accuracy"
                metrics_to_log[key] = stats["accuracy"]
                print(f" - {category}: {stats['accuracy']}")
    
    print("\nInitializing WandB...")
    
    # If run_id is provided, it resumes that run. Otherwise creates a new one.
    run = wandb.init(
        project=args.project,
        name=args.run_name,
        id=args.run_id,
        resume="allow" if args.run_id else None,
        job_type="evaluation"
    )
    
    wandb.log(metrics_to_log)
    print("\nSuccessfully logged to WandB!")
    wandb.finish()

if __name__ == "__main__":
    main()
