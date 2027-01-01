# ECG heartbeat classification

[Open the interactive dashboard](https://rajchavan00.github.io/ECG-Heartbeat-Classification/) · [How the models work](#how-the-models-work) · [Test results](#test-results) · [Trace a prediction](#one-beat-from-input-to-prediction) · [Find a function](#function-guide) · [Run locally](#run-locally)

**Can a classifier recognise rare heartbeat types when most examples belong to one class?** In the MIT-BIH test set, always predicting the most common class gets **82.76% accuracy** and misses all 3,774 beats in the other four classes. This project uses **macro F1** to give every class equal weight when choosing models.

Each input is one pre-segmented beat with 187 ordered signal values. The project trains a separate set of models for each task.

| Task | What the model predicts | Test beats | Selected model | Test macro F1 |
| --- | --- | ---: | --- | ---: |
| [MIT-BIH](reports/mit_metrics.csv) | One of five heartbeat groups | 21,892 | 1D CNN + Extra Trees | **92.55%** |
| [PTB](reports/ptb_metrics.csv) | Normal or abnormal | 2,909 | 1D CNN + LightGBM | **99.44%** |

> **Educational use only.** The CSVs lack patient IDs. Beats from one person may appear in multiple splits. These results measure performance on held-out beats and cannot establish performance on new patients or raw clinical recordings. Treat the outputs as ranking scores. They are uncalibrated and unsuitable for diagnosis.

[![Dashboard preview showing model comparisons and the MIT-BIH confusion matrix](assets/dashboard.png)](https://rajchavan00.github.io/ECG-Heartbeat-Classification/)

### Test a heartbeat in your browser

Open the [live model tester](https://rajchavan00.github.io/ECG-Heartbeat-Classification/#playground). Choose MIT-BIH or PTB, select **1D CNN** or **Logistic regression**, then pick a synthetic practice waveform. The waveform shows the 187 input samples. The bars show the fitted model’s class scores. Switch models on the same beat to compare their decisions. **Paste a beat** accepts one unlabelled, preprocessed 187-value row. The browser processes the values locally.

The four practice waveforms are mathematical shapes with no clinical labels. To serve the interactive tester locally, run `python -m http.server 8000 --directory docs` from the repository root and open `http://localhost:8000`. After retraining, run `python export_demo.py` to refresh the browser weights and examples.

**Try this in the dashboard.** Select MIT-BIH, choose **Tuned model**, and click **Show row %**. Read across the F row. The model recognised 77.78% of fusion beats despite 98.64% overall accuracy. Switch to **CNN** to see which errors changed.


## Project brief

- **Objective** — Compare models on five-class MIT-BIH and binary PTB heartbeat classification.
- **Why it matters** — High accuracy can hide missed beats in rare classes.
- **Approach** — Choose models with macro F1, inspect per-class errors and let readers compare predictions on the same input.
- **End goal** — Make each prediction traceable from the waveform to the class scores in an educational demo.

## One beat from input to prediction

A training CSV row contains 187 measurements followed by the correct label. Each row includes any padding supplied with the dataset. Only the 187 measurements go into the model during prediction. The model produces a score for each label in a fixed order.

| Dataset | Label order |
| --- | --- |
| MIT-BIH | 0 = N (normal group), 1 = S (supraventricular ectopic), 2 = V (ventricular ectopic), 3 = F (fusion), 4 = Q (other or unclassifiable) |
| PTB | 0 = normal, 1 = abnormal |

### Why the prediction changed from N to S

This example uses **index 1546** in the original MIT-BIH validation split, counting from zero. Its label was **S**. Both models initially favoured N. The other three scores were each below 0.01%, so the table shows the two largest scores.

| Step | N score | S score | Leading label |
| --- | ---: | ---: | :---: |
| CNN | 51.83% | 48.17% | N |
| Extra Trees | 75.00% | 25.00% | N |
| Equal-weight average | 63.41% | 36.58% | N |
| After class adjustment and normalisation | 40.95% | 59.05% | **S** |

1. **Combine the models.** `blend()` averages their scores for each class. S gets approximately `(0.481692 + 0.25) / 2 = 0.365846`.
2. **Adjust the decision.** `adjust()` multiplies S by 2.5 and V by 0.8. The unnormalised S score becomes `0.914615`, above N at `0.634147`.
3. **Choose the label.** Divide by the sum of all five adjusted scores. `argmax()` returns index 1, which maps to S.

**What did that trade-off cost?** Across all 17,511 validation beats, the adjustments raised correct S predictions from 375 to 399. False S predictions also rose, from 18 to 42. Overall validation macro F1 increased from 93.99% to 94.17%. The same rule was then applied to every test beat.

<details>
<summary><b>Run the example with the numbers above</b> · No training or model files required</summary>

After installing the dependencies, run this Python code from the repository root. The example uses rounded scores from the original validation run and the [saved decision rule](reports/mit_selection.json).

```python
import json
from pathlib import Path

import numpy as np
from prepare import TASKS
from select_models import adjust, blend

plan = json.loads(Path("reports/mit_selection.json").read_text())
scores = {
    "CNN": np.array([[0.518294, 0.481692, 0.0, 0.000013, 0.000001]]),
    "Extra Trees": np.array([[0.75, 0.25, 0.0, 0.0, 0.0]]),
}
average = blend(scores, plan["weights"])
final = adjust(average, plan["multipliers"])

for row in (average[0], final[0]):
    print(TASKS["mit"][row.argmax()], f"{row.max():.2%}")
```

Expected output with the published settings

```text
N 63.41%
S 59.05%
```

</details>

## How the models work

The baseline ignores the signal. Logistic regression and the tree models treat each time position as a separate feature. The CNN learns patterns across neighbouring positions. The ensemble combines scores from trained models.

| Model | How it makes a prediction | Example |
| --- | --- | --- |
| **Majority baseline** | Learns the most frequent training label and always predicts it. | On MIT-BIH it predicts N even if the entire waveform changes. |
| **Logistic regression** | Standardises each feature with training statistics, then adds its weighted contribution to a class score. | If a standardised sample is 2 and its coefficient is 0.4, it adds 0.8 to the raw score before conversion to probabilities. |
| **Random forest** | Trains trees on resampled rows. Each split searches a random subset of features for a useful threshold. The forest averages the trees’ class scores. | If three trees give S scores of 0.2, 0.6 and 0.7, their average is 0.5. |
| **Extra Trees** | Tests randomly drawn thresholds for candidate features and keeps the best available split. Here, each tree uses the full training set. | One tree might try sample 30 above 0.45 and another above 0.72. This diversity can reduce dependence on a single threshold. |
| **LightGBM** | Builds trees sequentially. It groups values into bins and expands the leaf that offers the largest reduction in loss. | If splitting one leaf reduces loss by 0.08 and another by 0.03, it expands the first one. |
| **XGBoost** | Adds trees that correct the current scores, with penalties to limit complexity. This project uses histogram splits and depth limits. | At a learning rate of 0.1, a new tree’s raw correction of 0.8 changes the score by 0.08. |
| **1D convolutional neural network (CNN)** | Slides the same learned filters along the time axis, then combines local patterns to score a whole beat. | A seven-sample filter can respond to a rapid rise in different parts of a waveform. |
| **Tuned ensemble** | Averages selected model scores, applies class multipliers and picks the highest score. | The worked example above shows how a 50/50 blend plus the S multiplier changed one prediction. |

The small numerical examples in this table illustrate the calculations. The performance table below uses actual held-out results.

<details>
<summary><b>Inside the CNN</b> · Layers, training functions and tensor shapes</summary>

[network.py](network.py) accepts a batch of beats. For a batch of 32, the shape changes as follows.

| Operation | Output shape | Purpose |
| --- | --- | --- |
| `tensor(x)` | `32 × 1 × 187` | Add one signal channel per beat. |
| First convolution block | `32 × 16 × 93` | Use 16 filters of width 7, then halve the time dimension with pooling. |
| Next three blocks | `32 × 32 × 46` → `32 × 64 × 23` → `32 × 96 × 11` | Combine progressively wider patterns with filters of widths 5, 5 and 3. |
| Flatten and dense layer | `32 × 1056` → `32 × 96` | Combine features from all remaining time positions. |
| Output layer and softmax | `32 × 5` or `32 × 2` | Produce one score per class for each beat. |

Each block applies `Conv1d`, `BatchNorm1d`, `ReLU` and `MaxPool1d`. Batch normalisation stabilises the scale of activations. ReLU changes negative values to zero. Max pooling keeps the largest value in each pair. For example, `[-2, 3, 1, 4]` becomes `[0, 3, 1, 4]` after ReLU and `[3, 4]` after pooling.

During training, weighted cross-entropy penalises errors on rare classes more heavily. For MIT-BIH, the weight for F relative to N is `(57,977 / 513)^0.35 ≈ 5.23`. This affects how the CNN learns. The later S and V multipliers affect only the final decision.

- `zero_grad()` clears old gradients. `loss.backward()` calculates new gradients. `AdamW.step()` updates the trainable weights.
- `Dropout(0.3)` randomly masks 30% of hidden activations on average during training. `net.eval()` disables dropout for prediction.
- The cosine schedule reduces the learning rate from 0.003 toward 0.0001. The highest validation macro F1 determines which epoch is saved.
- The output layer returns raw scores called logits. Cross-entropy accepts logits directly. `probs()` applies softmax during evaluation to obtain scores that sum to one.

</details>

## Test results

[MIT-BIH per-class results](reports/mit_classes.csv) · [PTB per-class results](reports/ptb_classes.csv)

Pick a class with few examples and compare recall with precision. Recall measures the share of its beats recovered. Precision measures the share of predictions for that class that were correct.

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

- The **MIT-BIH** blend got 21,594 of 21,892 beats right. It detected 126 of 162 fusion beats (77.78% recall). The most common error was predicting N for 86 S beats. The standalone CNN had a higher test macro F1 by 0.32 percentage points despite a lower validation score. [Per-class results](reports/mit_classes.csv)
- Of 2,909 **PTB** test beats, the selected blend misclassified 11 normal beats as abnormal and 2 abnormal beats as normal. Its sensitivity for the abnormal label was 99.90% and specificity was 98.64%. [Per-class results](reports/ptb_classes.csv)
- The approximate **95% bootstrap intervals** for the selected models’ macro F1 are 91.41–93.65% on MIT-BIH and 99.12–99.74% on PTB. They summarise 1,000 resamples of beats from one split. Repeated beats from the same patient can make these intervals too narrow.

### Calculate precision, recall and F1 by hand

Use the [fusion class F results](reports/mit_classes.csv) for the selected MIT-BIH model. It made 144 F predictions. Of these, 126 were correct and 18 were false positives. It also missed 36 actual F beats.

| Metric | Question | Calculation |
| --- | --- | --- |
| Precision | When the model predicted F, how often was it right? | 126 / (126 + 18) = **87.50%** |
| Recall | Of all actual F beats, how many did it find? | 126 / (126 + 36) = **77.78%** |
| F1 | How well did it balance precision and recall? | 2 × 126 / (2 × 126 + 18 + 36) = **82.35%** |
| Macro F1 | How did it perform across the five classes equally? | Mean of the five class F1 scores = **92.55%** |

<details>
<summary><b>Recalculate the fusion score from the report</b> · Python standard library only</summary>

Run this example from the repository root after cloning. It works without Kaggle access, downloaded weights or ML packages.

```python
import csv

with open("reports/mit_classes.csv", newline="") as file:
    rows = [r for r in csv.DictReader(file) if r["model"] == "Selected"]

fusion = next(r for r in rows if r["label"] == "F")
tp, fp, fn = (int(fusion[key]) for key in ("tp", "fp", "fn"))
print(f"Fusion F1 = {2 * tp / (2 * tp + fp + fn):.2%}")
print(f"Macro F1 = {sum(float(r['f1']) for r in rows) / len(rows):.2%}")
```

```text
Fusion F1 = 82.35%
Macro F1 = 92.55%
```

</details>

<details>
<summary><b>Read the other dashboard metrics</b></summary>

| Measure | How to interpret it |
| --- | --- |
| Accuracy | Fraction of all beats classified correctly. Frequent classes contribute more. |
| Balanced accuracy / macro recall | Average of the class recalls. Both names give the same value in this benchmark. |
| Macro precision / specificity | Average class precision or the average fraction of other-class beats correctly rejected, respectively. |
| Weighted F1 | Average F1 weighted by the number of true examples in each class. |
| ROC AUC / average precision | How well scores rank each class against the rest. Average precision summarises the precision–recall curve. |
| Matthews correlation coefficient / Cohen’s kappa | MCC measures association between predicted and actual labels. Kappa measures agreement beyond the expected chance level. |
| Log loss / Brier score | Lower is better. Log loss strongly penalises confident mistakes. The Brier score sums squared errors across classes and averages over beats. |

Undefined precision is set to zero. Curves use up to 61 points for display. The metric calculations use all observations.

</details>

## Function guide

Follow one run from raw CSV files to the published dashboard. **Training** fits the models. **Validation** chooses settings. **Testing** measures how the frozen choices perform on held-out beats.

```mermaid
flowchart TD
    A["Validate and split beats"] --> B["Fit classical models"]
    A --> C["Train CNN"]
    B --> D["Compare validation scores"]
    C --> D
    D --> E["Freeze models and decision rules"]
    E --> F["Score held-out beats"]
    E --> G["Predict a new segmented beat"]
    F --> H["Build dashboard"]
```

| Module | Main functions | Example or output |
| --- | --- | --- |
| [run.py](run.py) | `main()` runs each script in order and stops on failure. | `python run.py` starts the full benchmark. |
| [prepare.py](prepare.py) | `read()` checks each CSV. `keys()` identifies repeated signals. `deduplicate()` handles repeats and conflicts. `split()` preserves class proportions. `prepare()` saves partitions. | A labelled row of 188 values becomes 187 features and one target. Seven duplicate PTB rows were removed. |
| [train.py](train.py) | `candidates()` generates model configurations. `fit(task)` trains each one and saves the strongest validation result per family. | `model.fit(x, y)` learns from labels. `model.predict_proba(xv)` returns a score per class for each validation beat. |
| [network.py](network.py) | `build()` creates the CNN. `tensor()` adds a channel. `train()` updates weights. `probs()` returns class scores in batches. | `build(5)` creates a network with five outputs. |
| [select_models.py](select_models.py) | `fast_f1()` scores a candidate. `blend()` combines model scores. `adjust()` rescales classes. `choose()` saves the decision rule. | [MIT-BIH decision rule](reports/mit_selection.json) and [PTB decision rule](reports/ptb_selection.json) |
| [predict.py](predict.py) | `family_scores()` loads one fitted model. `predict()` applies the saved rule to an array of beats. | `predict("ptb", x)` maps an input of shape `(10, 187)` to scores of shape `(10, 2)`. |
| [evaluate.py](evaluate.py) | `metrics()` calculates scores and confusion matrices. `interval()` bootstraps macro F1. `curve()` reduces chart points. `evaluate()` writes reports. | [MIT-BIH results](reports/mit_scores.json) and [PTB results](reports/ptb_scores.json) |
| [dashboard.py](dashboard.py) | `load()` reads aggregate JSON. `render()` embeds results into the [HTML template](dashboard.html). | `python dashboard.py` rebuilds the dashboard without training. |
| [test_project.py](test_project.py) | Checks input validation, duplicates, metric arithmetic, model selection, confusion matrices, split isolation and inference. | `python -m unittest -v` runs up to seven checks. |

## Data and splits

[Kaggle ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) by Shayan Fazeli. This run used version 1. KaggleHub fetches the latest available version by default. Compare the [file hashes and split counts](reports/data.json) before interpreting a new run.

| Task | Source beats | Train | Validation | Test | Labels |
| --- | ---: | ---: | ---: | ---: | --- |
| MIT-BIH | 109,446 | 70,043 | 17,511 | 21,892 | N, S, V, F, Q |
| PTB | 14,552 | 9,308 | 2,328 | 2,909 | Normal, abnormal |

1. Validate the width, finite values and labels. Exclude conflicting duplicate groups and remove repeated waveforms within the training pool. Seven duplicate PTB rows were removed. No conflicting groups or non-finite entries were found.
2. Preserve the official MIT-BIH test file. Check for exact matches with its waveforms and exclude matching training rows (zero in this run). Reserve a stratified 20% of the provided training file for validation.
3. For PTB, combine the two files, deduplicate, hold out 20%, then reserve 20% of the remainder for validation. The split seed is 42. The waveform check uses hashes of all 187 float32 values. Near-duplicates and patient overlap can remain.

## Training and model selection

| Family | Search |
| --- | --- |
| Logistic regression | Training-only standardisation. C = 0.1 unweighted or C = 1.0 balanced |
| Extra Trees | 100 unweighted or 200 balanced trees |
| Random forest | 80 unweighted or 140 trees with balanced subsamples |
| LightGBM | 100, 180 or 160 rounds with 31, 47 or 31 leaves respectively. Only the third trial balances classes. |
| XGBoost | 100 rounds at depth 5 with learning rate 0.15, or 160 at depth 7 with rate 0.10. |
| 1D CNN | 20 epochs for MIT-BIH and 28 for PTB, with class weight exponents of 0.35 and 0.2. Keep the epoch with the highest validation macro F1. |

The exact paired settings are in the [MIT-BIH trials](reports/mit_trials.json) and [PTB trials](reports/ptb_trials.json). Each task has 12 classical trials including the baseline, plus one CNN run. The training histories show the score at each epoch for [MIT-BIH](reports/mit_cnn.json) and [PTB](reports/ptb_cnn.json).

**How the ensemble was selected.** For each task, the four strongest validation models enter a search over 21 choices. These include the best single model, six pairs with three weight settings each, and the equal-weight averages of the top three and top four models. The winning combination then tries eight multipliers for each class except the first. It keeps a change only if validation macro F1 improves. The test stage scores the frozen rules.

| Task | Selected configuration | Validation macro F1 |
| --- | --- | ---: |
| [MIT-BIH](reports/mit_selection.json) | 50% CNN (epoch 16) and 50% Extra Trees. Multiply S by 2.5 and V by 0.8, then normalise. | 94.17% |
| [PTB](reports/ptb_selection.json) | 50% CNN (epoch 19) and 50% LightGBM. No score adjustment. | 99.63% |

The PTB blend narrowly exceeded the CNN on validation macro F1 (99.6252% versus 99.6249%). Small differences can reverse across splits. Further model selection should use new development data and a fresh, preferably patient-disjoint, holdout.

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

### Predict one beat after training

Use the first validation beat to check the complete path through the saved models. Run this from the repository root after `python run.py` creates the data partitions and fitted models in `work/`.

```python
import numpy as np
from prepare import TASKS
from predict import predict

with np.load("work/mit_validation.npz") as data:
    x = data["x"][:1]  # Keep the batch dimension (1, 187)
    actual = int(data["y"][0])

scores = predict("mit", x)
print("Score shape", scores.shape)
print("Prediction", TASKS["mit"][scores[0].argmax()])
print("Actual", TASKS["mit"][actual])
```

The output has shape `(1, 5)`. For PTB, change the filename to `work/ptb_validation.npz` and use `"ptb"` for the task and label lookup. The output then has shape `(1, 2)`.

### Use existing files

The public repository includes code, scores and the dashboard. It excludes raw waveforms and fitted model files. Run the checks and rebuild the dashboard from a clean clone after installing dependencies.

```bash
python -m unittest -v
python dashboard.py
```

Five tests use the code and published reports. The two checks for split isolation and saved-model inference also require local partitions. Run all seven after training.

For command-line prediction, use fitted weights in `work/` and the matching selection JSON files in `reports/`. Replace the paths below with headerless CSV files containing exactly 187 finite samples per row. Exclude the target column. Only load model files you trust because Joblib deserialisation can execute code.

```bash
python predict.py mit path/to/mit_features.csv
python predict.py ptb path/to/ptb_features.csv
```

## References

- [Kachuee, Fazeli and Sarrafzadeh, ECG Heartbeat Classification: A Deep Transferable Representation (2018)](https://arxiv.org/abs/1805.00794)
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and [PTB Diagnostic ECG Database](https://physionet.org/content/ptbdb/1.0.0/)
- [Preprocessed data and its usage terms on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
