# ECG heartbeat classification

[Interactive dashboard](https://rajchavan00.github.io/ECG-Heartbeat-Classification/) · [MIT-BIH scores](reports/mit_metrics.csv) · [PTB scores](reports/ptb_metrics.csv) · [Run locally](#run-locally)

**Problem statement** — Given 187 samples from a pre-segmented ECG beat, predict its label and measure how often a classifier misses the less common classes. The five-class MIT-BIH task and the binary PTB task use different labels, separate models and independent evaluations.

A majority-only classifier gets 82.76% accuracy on MIT-BIH while missing every beat in four classes. **Macro F1** gives each class equal weight and is the selection criterion throughout this project.

[![Interactive dashboard showing the MIT-BIH benchmark and confusion matrix](assets/dashboard.png)](https://rajchavan00.github.io/ECG-Heartbeat-Classification/)

## Results on held-out beats

| Model | MIT-BIH accuracy | MIT-BIH macro F1 | PTB accuracy | PTB macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority | 82.76% | 18.11% | 72.19% | 41.92% |
| Logistic regression | 91.49% | 65.71% | 83.05% | 77.37% |
| Extra Trees | 97.57% | 87.29% | 97.80% | 97.23% |
| Random forest | 97.18% | 85.60% | 96.87% | 96.05% |
| LightGBM | 98.19% | 90.48% | 98.14% | 97.67% |
| XGBoost | 98.19% | 90.13% | 97.87% | 97.33% |
| 1D CNN | **98.72%** | **92.87%** | 99.45% | 99.31% |
| Validation-selected blend | 98.64% | 92.55% | **99.55%** | **99.44%** |

Each family contributes its best validation configuration. The bold entries show the largest observed test scores. The frozen models used for inference were chosen before test scoring.

### Which mistakes matter?

- **MIT-BIH** — The selected blend got 21,594 of 21,892 beats right. It detected 126 of 162 fusion beats (77.78% recall). The most common error was predicting N for 86 S beats. The standalone CNN had a higher test macro F1 by 0.32 percentage points despite a lower validation score. [Per-class results](reports/mit_classes.csv)
- **PTB** — Of 2,909 test beats, the selected blend misclassified 11 normal beats as abnormal and 2 abnormal beats as normal. Its sensitivity for the abnormal label was 99.90% and specificity was 98.64%. [Per-class results](reports/ptb_classes.csv)
- **Uncertainty** — Approximate 95% bootstrap intervals for the selected models' macro F1 are 91.41–93.65% on MIT-BIH and 99.12–99.74% on PTB. They represent variation across beats in one split. Repeated beats from the same patient can make these intervals too narrow.

> **Educational benchmark only.** The CSV files have no patient identifiers. A patient may contribute beats to more than one partition. These scores do not establish performance on unseen patients, continuous ECG streams or different devices. They cannot support diagnosis or treatment decisions. The model outputs are uncalibrated scores.

## Data and splits

[Kaggle ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) by Shayan Fazeli. This run used version 1. KaggleHub fetches the latest available version by default. Compare the [file hashes and split counts](reports/data.json) before interpreting a new run.

| Task | Source beats | Train | Validation | Test | Labels |
| --- | ---: | ---: | ---: | ---: | --- |
| MIT-BIH | 109,446 | 70,043 | 17,511 | 21,892 | N, S, V, F, Q |
| PTB | 14,552 | 9,308 | 2,328 | 2,909 | Normal, abnormal |

MIT-BIH uses 0 = normal group, 1 = supraventricular ectopic, 2 = ventricular ectopic, 3 = fusion, 4 = other/unclassifiable. PTB uses 0 = normal and 1 = abnormal. The last CSV column contains the label. The 187 sample columns include the supplied padding.

1. Validate the width, finite values and labels. Exclude conflicting duplicate groups and remove repeated waveforms within the training pool. Seven duplicate PTB rows were removed. No conflicting groups or non-finite entries were found.
2. Preserve the official MIT-BIH test file. Check for exact matches with its waveforms and exclude matching training rows (zero in this run). Reserve a stratified 20% of the provided training file for validation.
3. For PTB, combine the two files, deduplicate, hold out 20%, then reserve 20% of the remainder for validation. The split seed is 42. The waveform check uses hashes of all 187 float32 values. Near-duplicates and patient overlap can remain.

## Training and model selection

| Family | Search |
| --- | --- |
| Logistic regression | Training-only standardisation, C of 0.1 or 1.0, unweighted or balanced |
| Extra Trees | 100 unweighted or 200 balanced trees |
| Random forest | 80 unweighted or 140 trees with balanced subsamples |
| LightGBM | Three combinations of leaf count, iterations, learning rate and class balancing |
| XGBoost | Two combinations of depth, learning rate and boosting rounds |
| 1D CNN | Four convolution blocks, AdamW, cosine schedule, class-weighted loss and dropout. Save the highest validation macro F1 checkpoint. |

The exact paired settings are in the [MIT-BIH trials](reports/mit_trials.json) and [PTB trials](reports/ptb_trials.json). Each task has 12 classical trials including the baseline, plus one CNN run. The training histories show every checkpoint for [MIT-BIH](reports/mit_cnn.json) and [PTB](reports/ptb_cnn.json).

**Fine-tuning** — For each task, compare 21 candidate combinations of the strongest four families, including a single-model reference. Search eight score multipliers per non-reference class, one class at a time. Freeze the full decision rule using validation macro F1. The test stage evaluates each family and the frozen decision rule without refitting or selecting again.

| Task | Selected configuration | Validation macro F1 |
| --- | --- | ---: |
| [MIT-BIH](reports/mit_selection.json) | 50% CNN (epoch 16) and 50% Extra Trees. Multiply S by 2.5 and V by 0.8, then normalise. | 94.17% |
| [PTB](reports/ptb_selection.json) | 50% CNN (epoch 19) and 50% LightGBM. No score adjustment. | 99.63% |

The PTB blend narrowly exceeded the CNN on validation macro F1. Small differences can reverse across splits. Further model selection should use new development data and a fresh, preferably patient-disjoint, holdout.

### Reading the dashboard

Switch tasks, select a model and choose a comparison metric. The cards show test results. Toggle the matrix between counts and percentages of each actual class. The tuning record expands to show parameter values, scores and class counts.

The dashboard reports accuracy, macro precision, macro recall, specificity, macro and weighted F1, balanced accuracy, one-vs-rest ROC AUC, average precision, MCC, Cohen's kappa, log loss and Brier score. Balanced accuracy equals macro recall here. The Brier score sums squared errors over classes before averaging over beats. Undefined precision is set to zero. ROC and precision–recall curves are downsampled for display. Full scores use all rows.

## Run locally

Tested with Python 3.12 on Linux CPU. The dashboard works offline by opening [docs/index.html](docs/index.html) after downloading the project. No installation is necessary for viewing.

~~~bash
git clone https://github.com/rajchavan00/ECG-Heartbeat-Classification.git
cd ECG-Heartbeat-Classification
python -m venv .venv
~~~

Activate with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\activate.bat` in Windows Command Prompt. On Linux, install the CPU build of PyTorch first if desired.

~~~bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py
~~~

For a local copy, run `python run.py --data path/to/csv_folder`. The directory must contain `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv` and `ptbdb_abnormal.csv`. Use a fresh working copy for a new experiment, as the runner writes models, reports and dashboard files in place. Seeds reduce variability, though different libraries or CPUs may change the results.

| File | Purpose |
| --- | --- |
| [prepare.py](prepare.py) | Download through KaggleHub, validate and freeze splits |
| [train.py](train.py) | Fit the classical baselines and tuned candidates |
| [network.py](network.py) | Train separate 1D CNNs for 20 and 28 epochs |
| [select_models.py](select_models.py) | Freeze validation winners and decision rules |
| [evaluate.py](evaluate.py) | Export aggregate scores, curves, matrices and 1,000 bootstrap draws summarised as intervals |
| [dashboard.py](dashboard.py) | Rebuild the offline HTML from the aggregate reports |
| [test_project.py](test_project.py) | Validate data handling, score arithmetic, model selection, split isolation and inference |

### Saved models and checks

The public repository contains source, scores and the dashboard. Training writes weights to `work/`. Raw waveforms and fitted binaries stay out of the public repository. In a bundle that includes fitted weights, the following commands work after installing dependencies.

~~~bash
python -m unittest -v
python dashboard.py
python predict.py mit path/to/mit_features.csv
python predict.py ptb path/to/ptb_features.csv
~~~

Provide a headerless, label-free CSV with one preprocessed 187-sample segment per row from the corresponding benchmark. Do not supply raw recordings. Only load model files you trust. Joblib deserialisation can execute code. Two tests require local dataset partitions and will skip in a clean clone.

## References

- [Kachuee, Fazeli and Sarrafzadeh, ECG Heartbeat Classification: A Deep Transferable Representation (2018)](https://arxiv.org/abs/1805.00794)
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and [PTB Diagnostic ECG Database](https://physionet.org/content/ptbdb/1.0.0/)
- [Preprocessed data and its usage terms on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
