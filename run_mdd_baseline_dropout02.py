import sys

from run_mdd_ablation_30epochs import main


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend(
            [
                "--only",
                "baseline",
                "--epochs",
                "30",
                "--dropout",
                "0.2",
                "--result_txt",
                "Results/baseline_dropout02_30epochs_results.txt",
                "--run_output_dir",
                "Results/baseline_dropout02_30epochs_runs",
                "--log_dir",
                "Results/baseline_dropout02_30epochs_logs",
            ]
        )
    main()
