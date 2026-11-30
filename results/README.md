# Results

- `results_table.csv`: final test results (all model/setup versions + benchmarks), created once with frozen settings
- `rq_bootstrap.csv`: bootstrap comparisons for the research questions (1,000 resamples)
- `tuning_results.csv`: rolling-validation tuning results and chosen settings
- `test_predictions.npz`: saved test-set probabilities used for the charts
- `figures/`: charts for the report and slides (dpi 200)
- `models/`: saved models; only `app_model.joblib` and `app_model.csv` (which model, setup and feature columns the app uses) are committed to git
