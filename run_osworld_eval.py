"""
Run OSWorld Evaluation with Local Agent S

This script runs OSWorld benchmark tasks using your locally deployed Agent S.
"""

import os
import sys
import json
import logging
import argparse
import datetime
from pathlib import Path

# Add OSWorld to path
osworld_path = os.path.join(os.path.dirname(__file__), 'OSWorld-main', 'OSWorld-main')
sys.path.insert(0, osworld_path)

# Import OSWorld components
from desktop_env.desktop_env import DesktopEnv
from agent_s_osworld_adapter import PromptAgent

# Import OSWorld's evaluation utilities
sys.path.insert(0, osworld_path)
import lib_run_single


# Setup logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

datetime_str = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
log_dir = "osworld_eval_logs"
os.makedirs(log_dir, exist_ok=True)

file_handler = logging.FileHandler(
    os.path.join(log_dir, f"eval-{datetime_str}.log"), 
    encoding="utf-8"
)
console_handler = logging.StreamHandler(sys.stdout)

formatter = logging.Formatter(
    fmt="[%(asctime)s %(levelname)s %(module)s] %(message)s"
)
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

logger = logging.getLogger("osworld.eval")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Agent S on OSWorld benchmark"
    )
    
    # Agent S configuration
    parser.add_argument(
        "--grounding_url",
        type=str,
        default="http://localhost:8000/generate",
        help="URL for grounding model server"
    )
    parser.add_argument(
        "--main_model_url",
        type=str,
        default="http://localhost:11434/v1",
        help="URL for Ollama main model"
    )
    parser.add_argument(
        "--main_model_name",
        type=str,
        default="qwen2.5-coder:3b",
        help="Name of main model in Ollama"
    )
    
    # OSWorld environment configuration
    parser.add_argument(
        "--provider_name",
        type=str,
        default="vmware",
        choices=["vmware", "virtualbox", "docker", "aws"],
        help="Virtualization provider"
    )
    parser.add_argument(
        "--path_to_vm",
        type=str,
        default=None,
        help="Path to VM image (for vmware/virtualbox)"
    )
    parser.add_argument(
        "--os_type",
        type=str,
        default="Windows",
        choices=["Ubuntu", "Windows"],
        help="Operating system type"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI)"
    )
    parser.add_argument(
        "--screen_width",
        type=int,
        default=1920
    )
    parser.add_argument(
        "--screen_height",
        type=int,
        default=1080
    )
    
    # Evaluation configuration
    parser.add_argument(
        "--test_set",
        type=str,
        default="test_small.json",
        help="Test set file (test_small.json, test_all.json, test_nogdrive.json)"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=15,
        help="Maximum steps per task"
    )
    parser.add_argument(
        "--sleep_after_execution",
        type=float,
        default=3.0,
        help="Sleep time after each action"
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="./osworld_results",
        help="Directory to save results"
    )
    
    # Task filtering
    parser.add_argument(
        "--domain",
        type=str,
        default="all",
        help="Domain to evaluate (chrome, gimp, os, all)"
    )
    parser.add_argument(
        "--task_id",
        type=str,
        default=None,
        help="Specific task ID to run (if set, only runs this task)"
    )
    
    return parser.parse_args()


def load_test_set(args):
    """Load test set configuration."""
    test_file = os.path.join(
        osworld_path,
        "evaluation_examples",
        args.test_set
    )
    
    if not os.path.exists(test_file):
        logger.error(f"Test file not found: {test_file}")
        sys.exit(1)
    
    with open(test_file, 'r', encoding='utf-8') as f:
        test_meta = json.load(f)
    
    # Filter by domain if specified
    if args.domain != "all":
        if args.domain in test_meta:
            test_meta = {args.domain: test_meta[args.domain]}
        else:
            logger.error(f"Domain '{args.domain}' not found in test set")
            sys.exit(1)
    
    # Filter by task_id if specified
    if args.task_id:
        filtered = {}
        for domain, task_ids in test_meta.items():
            if args.task_id in task_ids:
                filtered[domain] = [args.task_id]
        test_meta = filtered
        
        if not test_meta:
            logger.error(f"Task ID '{args.task_id}' not found in test set")
            sys.exit(1)
    
    return test_meta


def load_checkpoint(checkpoint_file):
    """Load checkpoint from previous run."""
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
        logger.info(f"Loaded checkpoint: {checkpoint['completed_tasks']}/{checkpoint['total_tasks']} tasks completed")
        return checkpoint
    return None


def save_checkpoint(checkpoint_file, completed_tasks, total_tasks, completed_task_ids):
    """Save checkpoint for resume."""
    checkpoint = {
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "completed_task_ids": completed_task_ids,
        "last_updated": datetime.datetime.now().isoformat()
    }
    with open(checkpoint_file, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=2)
    logger.info(f"Checkpoint saved: {completed_tasks}/{total_tasks} tasks completed")


def run_evaluation(args):
    """Run the OSWorld evaluation."""
    logger.info("=" * 80)
    logger.info("Starting OSWorld Evaluation with Agent S")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  - Main Model: {args.main_model_name} @ {args.main_model_url}")
    logger.info(f"  - Grounding: {args.grounding_url}")
    logger.info(f"  - Provider: {args.provider_name}")
    logger.info(f"  - OS Type: {args.os_type}")
    logger.info(f"  - Test Set: {args.test_set}")
    logger.info(f"  - Domain: {args.domain}")
    logger.info(f"  - Max Steps: {args.max_steps}")
    logger.info("=" * 80)
    
    # Load test set
    test_meta = load_test_set(args)
    total_tasks = sum(len(tasks) for tasks in test_meta.values())
    
    # Setup checkpoint
    checkpoint_file = os.path.join(args.result_dir, "checkpoint.json")
    checkpoint = load_checkpoint(checkpoint_file)
    
    completed_task_ids = set()
    if checkpoint:
        completed_task_ids = set(checkpoint.get("completed_task_ids", []))
        logger.info(f"Resuming from checkpoint: {len(completed_task_ids)} tasks already completed")
        logger.info(f"Remaining tasks: {total_tasks - len(completed_task_ids)}")
    else:
        logger.info(f"Starting fresh evaluation: {total_tasks} tasks from {len(test_meta)} domains")
    
    # Initialize Agent S
    logger.info("Initializing Agent S adapter...")
    agent = PromptAgent(
        grounding_url=args.grounding_url,
        main_model_url=args.main_model_url,
        main_model_name=args.main_model_name,
        action_space="pyautogui",
        observation_type="screenshot",
        max_trajectory_length=5
    )
    
    # Initialize OSWorld environment
    logger.info("Initializing OSWorld environment...")
    env = DesktopEnv(
        provider_name=args.provider_name,
        path_to_vm=args.path_to_vm,
        action_space="pyautogui",
        screen_size=(args.screen_width, args.screen_height),
        headless=args.headless,
        os_type=args.os_type,
        require_a11y_tree=False  # We use screenshots
    )
    
    # Run evaluation on each task
    results = []
    task_num = 0
    
    for domain in test_meta:
        logger.info(f"\n{'='*80}")
        logger.info(f"Domain: {domain}")
        logger.info(f"{'='*80}")
        
        for task_id in test_meta[domain]:
            task_num += 1
            
            # Skip if already completed
            if task_id in completed_task_ids:
                logger.info(f"\n[Task {task_num}/{total_tasks}] {domain}/{task_id} - SKIPPED (already completed)")
                continue
            
            logger.info(f"\n[Task {task_num}/{total_tasks}] {domain}/{task_id}")
            
            # Load task configuration
            config_file = os.path.join(
                osworld_path,
                "evaluation_examples",
                "examples",
                domain,
                f"{task_id}.json"
            )
            
            if not os.path.exists(config_file):
                logger.warning(f"Config file not found: {config_file}")
                continue
            
            with open(config_file, 'r', encoding='utf-8') as f:
                example = json.load(f)
            
            instruction = example.get("instruction", "")
            logger.info(f"Instruction: {instruction}")
            
            # Create result directory
            example_result_dir = os.path.join(
                args.result_dir,
                "agent_s",
                domain,
                task_id
            )
            os.makedirs(example_result_dir, exist_ok=True)
            
            # Run single task
            try:
                # Note: run_single_example doesn't return score directly, it modifies scores list
                scores_list = []
                lib_run_single.run_single_example(
                    agent=agent,
                    env=env,
                    example=example,
                    max_steps=args.max_steps,
                    instruction=instruction,
                    args=args,
                    example_result_dir=example_result_dir,
                    scores=scores_list
                )
                score = scores_list[0] if scores_list else 0
                
                result = {
                    "domain": domain,
                    "task_id": task_id,
                    "instruction": instruction,
                    "score": score,
                    "success": score > 0
                }
                results.append(result)
                
                outcome = "SUCCESS" if score > 0 else "FAILED"
                logger.info("Result: %s (score: %s)", outcome, score)
                
                # Mark task as completed and save checkpoint
                completed_task_ids.add(task_id)
                save_checkpoint(checkpoint_file, len(completed_task_ids), total_tasks, list(completed_task_ids))
                
            except KeyboardInterrupt:
                logger.warning("\n\nEvaluation interrupted by user!")
                logger.info(f"Progress saved: {len(completed_task_ids)}/{total_tasks} tasks completed")
                logger.info(f"To resume, run the same command again.")
                raise
                
            except Exception as e:
                logger.error(f"Error running task {task_id}: {e}", exc_info=True)
                results.append({
                    "domain": domain,
                    "task_id": task_id,
                    "instruction": instruction,
                    "score": 0,
                    "success": False,
                    "error": str(e)
                })
                
                # Still mark as completed (even if error) to avoid retry loops
                completed_task_ids.add(task_id)
                save_checkpoint(checkpoint_file, len(completed_task_ids), total_tasks, list(completed_task_ids))
    
    # Save results summary
    results_file = os.path.join(args.result_dir, f"results_{datetime_str}.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    logger.info("\n" + "="*80)
    logger.info("EVALUATION SUMMARY")
    logger.info("="*80)
    
    total = len(results)
    successful = sum(1 for r in results if r.get("success", False))
    avg_score = sum(r.get("score", 0) for r in results) / total if total > 0 else 0
    
    logger.info(f"Total Tasks: {total}")
    logger.info(f"Successful: {successful} ({successful/total*100:.1f}%)")
    logger.info(f"Average Score: {avg_score:.3f}")
    logger.info(f"\nResults saved to: {results_file}")
    logger.info("="*80)
    
    # Clean up
    env.close()
    
    # Remove checkpoint file if all tasks completed
    if len(completed_task_ids) >= total_tasks:
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            logger.info("All tasks completed! Checkpoint file removed.")
    
    return results


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        results = run_evaluation(args)
        logger.info("\nEvaluation completed successfully!")
        return 0
    except KeyboardInterrupt:
        logger.warning("\nEvaluation interrupted by user")
        return 1
    except Exception as e:
        logger.error("\nEvaluation failed: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

