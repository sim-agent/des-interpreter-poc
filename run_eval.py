"""Run the automated Phoenix-backed DES evaluation suite."""

from datetime import datetime, timedelta
from time import perf_counter

from phx_eval.auto_evaluator import run_automated_evaluation


if __name__ == "__main__":
    start_time = datetime.now()
    start_counter = perf_counter() # File duration timing
    print(f"Evaluation started at: {start_time:%Y-%m-%d %H:%M:%S}")

    try:
        result = run_automated_evaluation() # does the real evaluation work.
        print("\nAutomated evaluation complete.")
        print(f"Output folder: {result['output_dir']}")
        failed = result.get("failed_prompts")
        if failed is None or failed.empty:
            print("  <none>")
        else:
            print(f"  {len(failed)} failed prompt-temperature row(s).")
            print(f"  Saved to: {result['output_dir'] / 'failed_prompts.csv'}")
            for _, row in failed.iterrows():
                print(
                    f"  - model={row.get('agent_model', row.get('interpreter_model', ''))} | "
                    f"T={row.get('temperature_label', '')} | "
                    f"prompt_id={row.get('prompt_id', '')} | "
                    f"expected={row.get('expected_parameter', '')} | "
                    f"predicted={row.get('predicted_parameter', '')} | "
                    f"reason={row.get('failure_root_cause', '')}\n"
                    f"    {row.get('prompt_text', '')}"
                )
    except RuntimeError as exc:
        print(f"\nEvaluation setup error:\n{exc}")
        raise SystemExit(1)
    finally:
        end_time = datetime.now()
        duration = perf_counter() - start_counter
        print(f"\nEvaluation ended at: {end_time:%Y-%m-%d %H:%M:%S}")
        print(f"Total duration: {timedelta(seconds=round(duration))}")
