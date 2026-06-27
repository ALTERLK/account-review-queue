# Account review queue

How much fraud can a review team find when it can inspect only two applications in every hundred?

In a replay of **205,011 synthetic bank account applications**, LightGBM sent 799 fraud cases to review, compared with 666 for logistic regression. Both queues had 4,099 places. The extra 133 detections displaced 133 legitimate referrals. A review is a request for human assessment. No account is automatically blocked.

![Two percent monthly queues compared on held-out applications](artifacts/review.svg)

**Recommendation.** Pilot a capacity-limited queue in shadow mode. Verify subgroup error rates and simulate shorter scheduling intervals before using a score to interrupt an applicant. The offline ranking requires a complete batch. The included API implements a different, fixed-cut policy for comparison.

[Results by budget](artifacts/holdout.csv) · [Monthly results](artifacts/monthly.csv) · [Independent SQL check](artifacts/sql_crosscheck.csv) · [中文业务摘要](BRIEF.zh.md) · [Study protocol](PROTOCOL.md)

## What the comparison measures

[Feedzai's BAF Base](https://github.com/feedzai/bank-account-fraud) has one million synthetic applications across eight months. The unit is an application, not a confirmed distinct account. This is a bank application benchmark. The simulation provides no estimate of performance on messaging, social or live customer traffic.

| Stage | Month indices | Rows | Use |
|---|---:|---:|---|
| Fit | 0–4 | 675,666 | Learn categories, scaling and model parameters |
| Validate | 5 | 119,323 | Choose boosting rounds by average precision and set the fixed cut-off |
| Test | 6–7 | 205,011 | Score without updating the models or cut-off |

The primary queue ranks each test month separately, rounds capacity down and breaks ties with a shared seeded permutation. All methods use the same eligible fields except for the stated ablation. A depth-three tree provides an interpretable rule baseline. The logistic model standardises inputs. The full and ablated boosted models use the same settings with separate early stopping.

| Ranker | Fraud found | Legitimate referrals | Precision | Recall |
|---|---:|---:|---:|---:|
| Shallow tree | 409 | 3,690 | 9.98% | 14.21% |
| Logistic regression | 666 | 3,433 | 16.25% | 23.14% |
| LightGBM without activity signals | 668 | 3,431 | 16.30% | 23.21% |
| LightGBM | **799** | **3,300** | **19.49%** | **27.76%** |

- **Uncertainty.** The gain over logistic regression was 4.62 percentage points of recall. A [paired bootstrap](artifacts/bootstrap.json) with 500 row resamples within months, recalculating both queues on every draw, gave a 95% percentile interval of +3.43 to +5.86 points. It conditions on the fitted models and observed months. These rows may not be independent.
- **Behavioural signals.** Dropping nine signals covering application velocities, location and branch counts, identity or device reuse and session activity reduced detections by 131. This measures the joint model change, not a causal effect of any single feature.
- **Capacity drift.** A validation cut-off selected for 2% routed 4,907 applications on the holdout. That was 808 more reviews (+19.7%) for 74 additional fraud cases and 734 more legitimate referrals. Of the extra reviews, 719 fell in month 6. A threshold that appears sustainable on one month can overload the next.
- **Who bears the errors?** The full queue missed 2,079 of 2,878 fraud cases. Its false-positive rate among legitimate applicants was 1.27% below age 50 and 3.49% at ages 50 and above. Age was withheld from the ranking inputs. Proxy effects and cohort mix merit investigation. See the [age audit](artifacts/age_audit.csv). A score alone does not justify denying an application.

## Run the packaged model

Python 3.12, tested on Windows x64. Use a clean environment. A system OpenMP runtime may be required by LightGBM on other platforms. The example payload is fictional. Use only synthetic inputs.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m uvicorn service:app --host 127.0.0.1 --port 8080
```

Open the local /docs page or use a second terminal.

```sh
curl -H "Content-Type: application/json" --data-binary @example.json http://127.0.0.1:8080/score
```

In Windows PowerShell use `curl.exe`. The service accepts batches of 1–512 applications. Each result contains a ranking score and a referral flag based on the month-5 cut-off. Scores are uncalibrated. New categorical values use all-zero indicators and appear in an aggregate counter. The service checks the feature order and model digest at load time. It is an offline demonstration with no live traffic, authentication layer or persistent personal data store.

## Reproduce the experiment

Download [BAF Base.csv from Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) under its terms, or use the helper below. If Kaggle requires interactive acceptance, place the original CSV at `data/Base.csv`. The helper verifies the CSV against the SHA-256 in `core.py`. Raw data and row-level scores are excluded from this package.

```sh
python download.py
python train.py data/Base.csv
python uncertainty.py
python verify.py data/Base.csv
python figure.py
python -m unittest -v
```

Training replaces the local model and tables. Restart the local API after retraining. Training also creates the untracked `artifacts/evaluation.npz` needed for the bootstrap and SQL audit. Independent runs on the same host reproduced all ten training and bootstrap outputs byte for byte. Floating-point differences across platforms are possible.

[SQLite window functions](audit.sql) independently reconstruct all four rankings and the frozen cut-off counts. [Full holdout replay](artifacts/replay.json) through FastAPI TestClient, in 401 batches, reproduced all 205,011 scores and decisions. This checks application logic and serialisation, not network throughput or production readiness.

## Source

Sérgio Jesus et al. [Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation](https://github.com/feedzai/bank-account-fraud/blob/main/documents/BAF_paper.pdf), NeurIPS 2022. [Dataset documentation](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf). This study defines its own feature exclusions, temporal split and operating budget. Its metrics should not be compared directly to benchmark results under a fixed false-positive rate.
