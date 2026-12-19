# Indian Cricket Team Member Face Identification

**Live demo:** https://indiancriclens-2005.streamlit.app

This project detects faces in an image and identifies each face as one of the
301 players retained from the Indian cricketer image dataset. Faces with low
cosine similarity to the predicted player's training embeddings are labeled
**Unknown**. It is an educational prototype for public figures, not a
general-purpose or surveillance system.

## Dataset and split

The Kaggle source dataset is organized as `data/raw/<player_name>/*.jpg`.
Preprocessing recorded 7,667 source images across 324 player folders. It kept
6,489 single-face crops before the minimum-class-size filter; 301 players and
6,206 crops remain in the embedding dataset, while 23 players with fewer than
15 usable faces were dropped. Ravi Shastri's source files were corrupt and
were excluded as unreadable during preprocessing.
Folder slugs are shown as display names after removing trailing digits,
replacing underscores with spaces, and title-casing.

The fixed, stratified split (seed 42) contains 5,002 training faces and 1,204
test faces (four test faces per player). Training and cross-validation use
only the training rows.
The test split is reserved for reporting and is never used for fitting,
hyperparameter tuning, model selection, data cleaning, or threshold
calibration. The deployed model is fitted only on training rows.

## Pipeline

```text
data/raw/<player>/
        |
        v
MTCNN on CPU -> validate, crop to 160x160, remove unusable/duplicate faces
        |
        v
stratified train/test metadata -> FaceNet (InceptionResnetV1, vggface2)
        |
        v
L2-normalized 512D embeddings -> train-only CV model comparison
        |
        +--> outlier-cleaning / horizontal-flip experiment
        |       -> CV-selected final configuration
        +--> leave-players-out Unknown threshold calibration
        |
        v
CLI prediction / Streamlit upload UI
```

FaceNet uses MPS when available and otherwise CPU. MTCNN stays on CPU because
the project's PyTorch version crashed with adaptive pooling on MPS.

## Setup and running

Run commands from the project root using the existing Python 3.11 virtual
environment:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Install the dependencies listed in `requirements.txt`; `requirements-lock.txt`
records the exact versions resolved in the project virtual environment. Place
the dataset under `data/raw/` before running the first two modules.

For a fresh dataset copy, the initial preparation order is:

```bash
python -m src.preprocess       # raw images -> processed 160x160 face crops
python -m src.embeddings       # FaceNet embeddings and split metadata
python -m src.train            # initial baseline CV comparison (SVM/KNN)
```

In this already-prepared workspace, **do not rerun those three commands**:
preprocessing regenerates `data/processed/`, and the baseline trainer writes
the existing model and report paths. Start with the new-output finalization
steps instead:

```bash
python -m src.improve          # cleaning/flip experiment and CV selection
python -m src.train_final      # fit final train-only model and test report
python -m src.unknown          # leave-players-out Unknown calibration
python -m src.predict --image data/raw/virat_kohli/Image_1.jpg --topk 5
streamlit run app.py
python -m src.scaling          # accuracy vs. number of represented players
```

The preprocessing and embedding outputs already exist for this project; they
were not regenerated as part of the final model work. The experiment writes
additional flipped-image embeddings to
`data/processed/facenet_flipped_embeddings.npy`.

The CLI prints each face's predicted display name, calibrated confidence,
bounding box, and top-k candidates. `--out annotated.jpg` optionally saves an
annotated copy and refuses to overwrite an existing file. The Streamlit UI
accepts JPG, JPEG, PNG, and WEBP uploads, shows face boxes and top-5
candidates, and provides a sidebar threshold slider. It reports when no face
is found and recognizes only players present in the training set.

CLI smoke tests used training-split raw images from three different players:
Virat Kohli was identified at 0.437 confidence; M.S. Dhoni and Rohit Sharma
were labeled Unknown at 0.229 and 0.234, respectively, because they fell below
the default threshold. An abstract non-face image correctly produced "No face
found." This demonstrates that the conservative Unknown threshold can reject
known players; it can be adjusted in the UI.

## Model selection and results

FaceNet embeddings are L2-normalized. The baseline uses the Phase 4
train-only-CV winners: RBF SVM (`C=10`, `gamma=scale`) and cosine KNN (`k=3`).
The improvement experiment uses stratified three-fold CV on training rows to
compare RBF SVM (`gamma=scale` or `0.1`) and cosine KNN (`k=3` or `5`) under
baseline, cleaning-only, flip-only, and combined settings. `C=10` was selected
in the earlier train-only hyperparameter search. Cleaning thresholds are
selected on training folds, and cleaning never reduces a class below ten
training faces. Test metrics below are reported after CV selection only.

| Setting | Model | CV top-1 | Test top-1 | Test top-5 | Test macro F1 |
|---|---|---:|---:|---:|---:|
| Baseline | RBF SVM | 0.7827 | 0.7899 | 0.8513 | 0.7869 |
| Baseline | Cosine KNN | 0.7829 | 0.8015 | 0.8289 | 0.7864 |
| Cleaning only | RBF SVM | 0.7703 | 0.7633 | 0.8056 | 0.7694 |
| Cleaning only | Cosine KNN | 0.7735 | 0.7542 | 0.7832 | 0.7374 |
| Flip only | RBF SVM | 0.7855 | 0.7949 | 0.8513 | 0.7903 |
| Flip only | Cosine KNN | **0.7869** | **0.8081** | 0.8272 | **0.7936** |
| Cleaning + flip | RBF SVM | 0.7735 | 0.7658 | 0.8106 | 0.7715 |
| Cleaning + flip | Cosine KNN | 0.7783 | 0.7625 | 0.7899 | 0.7448 |

Flip-only had the best CV accuracy, so it is the adopted setting.
Cosine KNN's CV advantage over RBF SVM in that setting was only 0.0014, below
the configured 0.01 margin for calling KNN clearly better. The final model is
therefore a flip-augmented RBF SVM (`C=10`, `gamma=scale`). Its SVM
decision-function ranking determines the predicted class; CV-calibrated
probabilities provide displayed confidence scores, while cosine similarity
drives Unknown rejection.

| Final model test metric | Result |
|---|---:|
| Top-1 accuracy | 0.7949 |
| Top-5 accuracy | 0.8513 |
| Macro F1 | 0.7911 |
| Test faces | 1,204 |
| Training faces used, including flips | 10,004 |

Per-class metrics are in `reports/per_class_metrics_final.csv`; the chart of
the 20 best and worst classes by F1 is `reports/f1_best_worst.png`. Because
there are many classes, the project reports the 20 most confused player pairs
in `reports/top_confusions_final.csv` and plots a confusion matrix only for
the 15 configured well-known players in
`reports/selected_confusion_matrix.png`.

### Unknown rejection

The rejection score is cosine similarity between the flip-averaged query
embedding and either the nearest augmented training embedding of the
classifier-predicted player or that player's normalized embedding centroid.
Calibration uses three-fold out-of-fold predictions for 271 known players
(4,505 faces) and holds 30 complete player identities (497 train faces) out
as unknowns. It never uses the test split.

The nearest-training-embedding score performed better than the class-centroid
score at the required minimum of 85% known-face acceptance, so it is selected.
The configured default threshold is **0.6397**. It accepts 85.02% of known
faces, 91.41% of those accepted known faces are correctly classified, and it
rejects 55.53% of held-out unknown faces.

| Similarity method | Threshold | Known acceptance | Accuracy when accepted | Unknown rejection |
|---|---:|---:|---:|---:|
| Nearest training embedding (selected) | **0.6397** | **85.02%** | **91.41%** | **55.53%** |
| Class centroid | 0.5499 | 85.02% | 87.70% | 35.01% |

Nearest-training score trade-off at several thresholds:

| Threshold | Known acceptance | Accuracy when accepted | Unknown rejection |
|---:|---:|---:|---:|
| 0.5000 | 95.98% | 82.45% | 10.06% |
| 0.6000 | 88.17% | 88.85% | 38.03% |
| **0.6397** | **85.02%** | **91.41%** | **55.53%** |
| 0.7000 | 78.65% | 95.31% | 74.04% |

Increasing the threshold rejects more held-out unknown players but also
reduces known-face coverage. These unknowns are excluded training-set players,
not arbitrary people or a substitute for testing on a separate unknown-person
dataset. The full threshold table, chart, and calibration details are in
`reports/unknown_tradeoff.csv`, `reports/unknown_tradeoff.png`, and
`reports/unknown_calibration.json`. The test split is excluded from calibration.

### Final pipeline test results

After fixing the model and the train-calibrated cosine threshold, the deployed
pipeline was evaluated on the 1,204 held-out test rows using their saved,
flip-averaged FaceNet embeddings. The test rows were not used for fitting or
threshold selection; the configured cosine threshold remains 0.6397.

| Metric | Result |
|---|---:|
| Test faces accepted | 86.63% (1,043/1,204) |
| Top-1 accuracy among accepted faces | 90.03% |
| Overall top-1 accuracy (Unknown counts as wrong) | 77.99% |
| Correctly classified faces rejected as Unknown | 1.88% (18/957) |

### Scaling experiment

`python -m src.scaling` evaluates 15, 50, 100, 200, and all 301 players using
three fixed random seeds and the same per-player train/test rows. The CSV
reports mean and standard deviation for top-1 and top-5 accuracy;
`reports/scaling.png` plots the results.

| Players | Top-1 mean ± std | Top-5 mean ± std |
|---:|---:|---:|
| 15 | 0.8278 ± 0.0347 | 0.9722 ± 0.0096 |
| 50 | 0.8133 ± 0.0076 | 0.9117 ± 0.0189 |
| 100 | 0.8050 ± 0.0238 | 0.8692 ± 0.0076 |
| 200 | 0.8004 ± 0.0166 | 0.8537 ± 0.0088 |
| 301 (all) | 0.7949 ± 0.0000 | 0.8513 ± 0.0000 |

## Deployment

The self-contained Streamlit bundle is in `deploy/`. From the project root,
rebuild it from the existing final model and train embeddings (this does not
retrain or change the model):

```bash
python -m src.package_deploy
```

The app loads only these five model artifacts:

| Runtime artifact | Size |
|---|---:|
| `deploy/models/final_classifier.joblib` | 44,248,575 bytes (42.2 MiB) |
| `deploy/models/final_label_encoder.joblib` | 4,400 bytes |
| `deploy/models/class_display_names.joblib` | 4,487 bytes |
| `deploy/models/final_reference_embeddings.npz` | 18,982,629 bytes (18.1 MiB) |
| `deploy/models/final_model_settings.joblib` | 329 bytes |

Each bundled artifact is below 100 MB. The FaceNet VGGFace2 checkpoint is a
separate runtime download (111,898,327 bytes / 106.7 MiB); `facenet-pytorch`
downloads it to the Torch cache on first startup, so it is not committed in
the bundle. Internet access is needed for that first download. The bundle
contains only `app.py`, the imported modules in `src/`, the five artifacts,
and `deploy/requirements.txt`; it does not include raw images, processed
datasets, or experiment reports.

The deployment requirements are pinned in `deploy/requirements.txt`; the
bundle contains the same pins as `deploy/requirements.txt`. Linux installs use
the CPU-only PyTorch wheels. To test locally with Python 3.11:

```bash
python3.11 -m venv .venv-deploy
source .venv-deploy/bin/activate
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/app.py
```

To deploy, push the repository to GitHub, create a Streamlit Community Cloud
app, select the repository and branch, set the main file to `deploy/app.py`,
and choose Python 3.11 in the app settings. Community Cloud reads
`deploy/requirements.txt` next to the entrypoint. The app keeps uploads in
memory, shows that it recognizes only training-set players, and downsizes
images with a longest side above 1280 pixels before detection.

For a local upload smoke test using `data/raw/virat_kohli/Image_10.jpg`
(1600 × 1000), the Streamlit process peaked at **675.39 MiB RSS** during its
initial model load and image processing. A subsequent upload smoke test on the
packaged app measured **511.89 MiB RSS** while processing `Image_11.jpg`
(1600 × 1000). These are local Apple Silicon measurements (FaceNet on MPS
when available, MTCNN on CPU); Community Cloud memory use can differ.

## Limitations, ethics, and future work

- There are about 17 training faces per retained player and only four test
  faces per player, so per-class metrics are noisy.
- Lighting, pose, age, image quality, and look-alikes (including relatives)
  can cause errors. Women's players and less prominent players may have fewer
  usable source images.
- Twenty-three players were excluded because they had fewer than 15 usable
  faces. The source data also contained unreadable files.
- The source dataset's license must be checked before redistribution. Treat
  face images and derived embeddings as sensitive personal data and follow
  applicable privacy rules.
- This project is limited to identifying public figures represented in the
  training dataset. It is not intended for surveillance, access control, or
  decisions about people.
- Future work could compare ArcFace/InsightFace embeddings, improve face
  alignment, and collect more balanced, licensed images per player. An
  optional transfer-learning CNN comparison has not been implemented.
