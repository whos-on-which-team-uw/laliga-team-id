# Who's on Which Team?
### Player Detection and Club Identification in La Liga Matches using Fine-Tuned YOLO + CNN

**Gus Alghamdi** and **Karry Cheng** · Deep Learning Final Project, University of Washington

---

## Project Overview

Given a frame from a La Liga TV broadcast, the system

1. **detects** every player, goalkeeper, referee and the ball with a fine-tuned **YOLOv8** detector, and
2. **names each player's club** from their uniform with a **club classifier** (ResNet-18, 18 La Liga clubs).

```
broadcast frame ──► YOLOv8n (player / goalkeeper / referee / ball) ──► crop of each player ──► ResNet-18 ──► box + club name
```

**Data:** SoccerNet-v3 frames and boxes of the **79 La Liga games** (official split: 54 train / 12 validation / 13 test games).
SoccerNet labels players only as team *left / right*, so the **club labels are created automatically**: teams switch sides at halftime (each image records its half), and the game folder names the two clubs; a color-consistency step decides for each game which kit belongs to the home club. No image was labeled by hand.

**What we compare**

* Four club classifiers: an **MLP on jersey colors** (baseline), **our CNN**, our CNN **tuned with Optuna**, and **ResNet-18 transfer learning**, tested on new moments of matches seen in training (*seen matches*) and on **matches never seen in training** (*unseen matches*, the real test).
* The detector: precision, recall and mAP@0.5 per class on the unseen test matches.
* The full pipeline **with vs. without YOLO**, and the effect of knowing the two clubs of a match.

## Results

All numbers are on the SoccerNet **test** matches (never used for training or model selection). Full tables are in [`results/`](results/), and the complete step-by-step report with code, training logs, charts and analysis is the notebook [`notebooks/Final_Project_GusAlghamdi_KarryCheng.ipynb`](notebooks/Final_Project_GusAlghamdi_KarryCheng.ipynb).

**Club identification (one player crop at a time)**

| Model | Seen matches | Unseen matches | Unseen macro F1 |
|---|---|---|---|
| Majority class (always Real Madrid) | 26.4 % | 37.0 % | – |
| MLP on jersey colors (baseline) | 67.7 % | 48.0 % | 0.43 |
| CNN from scratch | 70.7 % | 52.8 % | 0.44 |
| CNN tuned with Optuna | 81.4 % | 59.9 % | 0.48 |
| **ResNet-18 transfer learning** | **88.4 %** | **65.3 %** | **0.54** |

![Model comparison](results/figures/model_comparison.png)

![Per-club accuracy](results/figures/per_club_accuracy.png)

The confusion matrix shows *what* the hard clubs are mistaken for: Granada (dark test-match kit) → Eibar, Barcelona, Malaga; Espanyol → Leganes and Real Sociedad (blue-and-white stripes); Malaga's white shirts → Real Madrid.

![Confusion matrix on unseen matches](results/figures/confusion_matrix_unseen.png)

**Detection (YOLOv8n, 13 unseen test matches, 14,446 boxes)**

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| player | 92.3 % | 90.9 % | 94.6 % |
| goalkeeper | 88.3 % | 70.8 % | 82.4 % |
| referee | 76.0 % | 85.7 % | 81.5 % |
| ball | 82.4 % | 57.6 % | 66.6 % |
| **all** | **84.7 %** | **76.2 %** | **81.3 %** |

![YOLO training](results/figures/yolo_training.png)

**Full pipeline (unseen matches)**: YOLO finds 93.5 % of the players and costs only about 3 points of club accuracy (65.3 % → 62.5 % end to end). Restricting each player to the **two clubs playing** raises end-to-end accuracy from 58.4 % to **75.6 %**.

### Training curves

Training loss per iteration (top) and validation accuracy per epoch (bottom); the epoch with the best validation accuracy is kept (early stopping).

| MLP on jersey colors | CNN from scratch |
|---|---|
| ![MLP](results/figures/mlp_training.png) | ![CNN](results/figures/cnn_training.png) |
| **CNN tuned with Optuna** | **ResNet-18 transfer learning** |
| ![Tuned CNN](results/figures/cnn_tuned_training.png) | ![ResNet-18](results/figures/resnet18_training.png) |

Optuna search (12 trials, 6 stopped early by the median pruner) and the importance of each hyperparameter:

![Optuna search](results/figures/optuna_search.png)

### Example results

**YOLO detections on unseen test matches** (blue = player, cyan = goalkeeper, white = referee, ball): all outfield players are found even far from the camera; the ball is found in the close-up replay but missed in the wide view.

![YOLO detections](results/figures/yolo_detections.jpg)

**Full pipeline: YOLO + club classifier.** Per player, Malaga's dark away kit is called "Granada CF" and Malaga's white shirts "Real Madrid":

![Pipeline, per player](results/figures/pipeline_per_player.jpg)

**Same frames when each player may only get one of the two clubs playing:** the close-up (Malaga vs. Barcelona) goes from 1 to 3 of 4 players correct; in the wide view the dark Malaga kit, never learned, is still wrong. Over all unseen matches this rule raises end-to-end accuracy from 58.4 % to 75.6 %.

![Pipeline, known match clubs](results/figures/pipeline_known_clubs.jpg)

**Why some clubs fail: training kits (left) vs. unseen-match kits (right)** for the four hardest clubs. Granada wears a kit never seen in training; Espanyol and Real Sociedad wear blue-and-white stripes like other clubs.

![Kits train vs test](results/figures/kits_train_vs_test.jpg)

*Images: SoccerNet-v3 frames (La Liga broadcasts), shown as research examples; see Acknowledgments.*

**Main finding:** detection is not the bottleneck; recognizing a club in a *new* match is. Clubs change kits between matches (Granada's test-match kit never appears in training: 2 %), several clubs wear look-alike blue-and-white stripes (Espanyol 5 %, Real Sociedad 19 %), and unclear white kits are pulled toward Real Madrid, the most common club.

## Repository Structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py      # entry point: reproduces the whole project (data → classifiers → YOLO → pipeline)
│   ├── utils.py     # data download & preparation, automatic club labels, training loop, metrics, pipeline
│   ├── model.py     # ColorMLP, CNNModel, ClubResNet, model loading
│   └── config.py    # all paths, hyperparameters and model links
├── data/            # placeholder: SoccerNet data is downloaded here (NDA, not in git; see data/README.md)
├── checkpoints/     # trained models (downloaded automatically by the demo)
├── demo/
│   ├── demo.py      # demo script
│   ├── demo.ipynb   # the same demo as a notebook
│   └── samples/     # input images for the demo
├── notebooks/       # full report notebook: code, logs, tables, charts and analysis
└── results/         # result tables and figures of our run; the demo writes its output to results/demo/
```

## Setup Instructions

1. **Python 3.10 or newer.** A GPU is needed only for training; the demo runs on a CPU.
2. Get the code and install the dependencies:
   ```bash
   git clone https://github.com/whos-on-which-team-uw/laliga-team-id.git
   cd laliga-team-id
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   In Google Colab, only `!pip install -r requirements.txt` is needed.

## How to Run the Demo

```bash
python demo/demo.py
```

On the first run the two trained models (about 50 MB in total) are downloaded into `checkpoints/`. The demo then processes every image in `demo/samples/`, which contains six sample images from the **unseen test matches** (the true club is in each file name):

* **full broadcast frames** (wider than tall): YOLO detects players, goalkeepers, referees and the ball, and each player gets a club name;
* **single player crops** (taller than wide): the club classifier shows its top-3 clubs.

Options:

```bash
python demo/demo.py --input path/to/frame.jpg                # one image or a folder
python demo/demo.py --clubs "Real Madrid,Malaga"             # use the two clubs playing (more accurate)
```

The same demo is available as a notebook: `demo/demo.ipynb`.

## Expected Output

The terminal shows one line per image. For the six included samples:

```
frame1_LasPalmas-RealMadrid.jpg          -> 22 players, 0 goalkeepers, 4 referees, 1 balls
frame2_RealMadrid-AtlMadrid.jpg          -> 19 players, 0 goalkeepers, 2 referees, 0 balls
frame3_RealMadrid-Betis_closeup.jpg      -> 2 players, 0 goalkeepers, 1 referees, 1 balls
player1_AtlMadrid.jpg                    -> Atl. Madrid (65 %)
player2_Valencia.jpg                     -> Valencia (47 %)
player3_LasPalmas.jpg                    -> Las Palmas (99 %)

Saved 6 annotated images and predictions.csv to results/demo
```

and `results/demo/` contains

* `<image>_result.jpg`: the image with colored boxes (yellow = player with its club name, green = goalkeeper, magenta = referee, red = ball), or for a player crop its top-3 clubs with probabilities;
* `predictions.csv`: one row per detected box (role, detection confidence, club, club probability, box coordinates) or per crop (top-3 clubs).

The output of our run is included in [`results/demo/`](results/demo/), for example `frame1_LasPalmas-RealMadrid_result.jpg`:

![Demo output](results/demo/frame1_LasPalmas-RealMadrid_result.jpg)

Most players get the right club (yellow Las Palmas, white Real Madrid); a few players in unusual poses are mislabeled (e.g. "Villarreal", "Espanyol" near the center circle). Numbers can differ slightly on another machine (CPU vs. GPU).

## Pre-trained Models

| Model | File | Download |
|---|---|---|
| Club classifier: ResNet-18, 18 La Liga clubs | `club_classifier.pt` | [Google Drive](https://drive.google.com/file/d/1Ncel4WSPDct73c2mZ8bDUiUuALU0H1TX/view?usp=sharing) |
| Detector: YOLOv8n, player / goalkeeper / referee / ball | `yolo_best.pt` | [Google Drive](https://drive.google.com/file/d/1GOXW8Zt-OvzItpk1yycz_3ECT-sQNB1V/view?usp=sharing) |

The demo downloads them automatically. To download by hand, save them as `checkpoints/club_classifier.pt` and `checkpoints/yolo_best.pt`.

## Reproducing the Results

Training needs the SoccerNet-v3 frames, which are shared under the **SoccerNet NDA**:

1. Request access to the gated Hugging Face dataset [SoccerNet/SoccerNet_raw_HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ).
2. Create a Hugging Face **read** token and log in: `hf auth login`.
3. Run everything (about 2 hours on a T4 GPU; about 17 GB of downloads):
   ```bash
   python src/main.py --steps all              # or: data, classifiers, yolo, pipeline (comma-separated)
   python src/main.py --steps classifiers --optuna     # also re-run the Optuna search
   ```

| Step | What it does | Time (T4) | Output |
|---|---|---|---|
| `data` | download 79 La Liga games, read all boxes, cut 64,658 player crops, automatic club labels, write YOLO files | ~25 min | `data/` |
| `classifiers` | train MLP, CNN, tuned CNN, ResNet-18; evaluate on seen / unseen matches | ~25 min | `results/club_results.csv`, `checkpoints/club_classifier.pt` |
| `yolo` | fine-tune YOLOv8n for 25 epochs, evaluate on the test matches | ~55 min | `results/yolo_test_results.csv`, `checkpoints/yolo_best.pt` |
| `pipeline` | YOLO + classifier on all test images, with vs. without YOLO | ~5 min | `results/pipeline_results.csv` |

A random seed (55) is fixed for the data split, the weights, Optuna and YOLO. GPU arithmetic is not fully deterministic, so a rerun can differ by about a point.

### Training setup and hyperparameters

All values are in [`src/config.py`](src/config.py).

* **Split:** the official SoccerNet game split (train 54 / validation 12 / test 13 games), so test matches are never seen in training. 15 % of the action groups (an action image and its replays) of every training game are held out as the *seen-match* test set.
* **Inputs:** player crops resized to 96 × 48 pixels (players at least 24 px tall); random horizontal flips during training (except the MLP).
* **Loss:** cross-entropy with **class weights** (inverse class frequency), because Real Madrid and Barcelona make up half of the training crops.
* **Optimizer:** Adam; **early stopping** keeps the epoch with the best validation accuracy; the best image model on validation accuracy (ResNet-18) is used in the pipeline.

| Model | Architecture | Learning rate | Weight decay | Batch | Epochs | Dropout |
|---|---|---|---|---|---|---|
| MLP | 256 → 128 → 64 → 18, on an HSV color histogram (shirt + whole crop) | 1e-3 | 1e-4 | 256 | 30 | 0.3 |
| CNN | 3 × (conv 3×3 → batch norm → ReLU → max pool), 32-64-128 channels → FC 128 → 18 | 1e-3 | 1e-4 | 128 | 20 | 0.3 / 0.5 |
| CNN tuned | same, 48-96-192 channels (Optuna: 12 trials × 5 epochs, TPE sampler, median pruner) | 2.6e-4 | 6.1e-5 | 256 | 20 | 0.38 / 0.21 |
| ResNet-18 | ImageNet weights, new last layer (512 → 18), whole network fine-tuned, input enlarged to 192 × 96 | 1e-4 | 1e-4 | 128 | 8 | – |
| YOLOv8n | COCO-pretrained, 4 classes, image size 960 (to help with the small ball), AdamW (chosen by Ultralytics) | 1.25e-3 | 5e-4 | 16 | 25 | – |

The full report notebook (all steps with their outputs and our answers to the analysis questions) is [`notebooks/Final_Project_GusAlghamdi_KarryCheng.ipynb`](notebooks/Final_Project_GusAlghamdi_KarryCheng.ipynb).

## Limitations and future work

**Kits and seasons.** Our unseen-match test spans several seasons (2014–2017), so many test kits never appear in training. This is the main source of error: clubs with new kits (Granada, Espanyol) score below 10%. When kits match, as in our seen-match test, ResNet-18 reaches 88.4% (94.1% with the two-club rule). A model trained and tested within one season would likely score close to that, but would need retraining each season. Next steps: clustering each frame's players into two kits before naming clubs, and training on more seasons so every kit is seen.

**Frozen YOLO backbone (tested).** We also trained YOLOv8n with its pretrained COCO backbone frozen (`freeze=10` in Ultralytics), with the same settings and test matches as our main model. It was slightly worse overall: 80.0% vs. 81.3% mAP@0.5 on the unseen matches. Freezing hurt the hardest classes, the ball (62.8% vs. 66.6%) and goalkeepers (77.1% vs. 82.4%), because the frozen layers cannot adapt to tiny, blurry balls and varied goalkeeper kits, while referees improved (86.6% vs. 81.5%). Fine-tuning all layers is the better choice for our data. Full table: `results/yolo_frozen_vs_full.csv`; experiment notebook: `notebooks/YOLO_Frozen_Experiment_GusAlghamdi_KarryCheng.ipynb`.

**The two-club rule and chance level.** When each player may only get one of the two clubs playing, a random guess already scores about 50%. Our 79.6% with the two-club rule (75.6% end to end) is therefore about 30 points above chance, similar to the gain of our 18-club result (65.3%) over always guessing the most common club (37.0%). The rule makes the task easier more than it makes the model better. A fair next baseline is a simple color-clustering method (k-means with two groups on each frame's player colors), which may already separate the two kits well; comparing against it would show how much deep learning really adds here.

## Acknowledgments

* **SoccerNet-v3** dataset (frames, boxes and splits): A. Cioppa, A. Deliège, S. Giancola et al., *Scaling up SoccerNet with multi-view spatial localization and re-identification*, Scientific Data, 2022; and *SoccerNet-v2*, CVPR Workshops 2021. Frames used under the SoccerNet NDA for non-commercial research. [soccer-net.org](https://www.soccer-net.org/)
* **Ultralytics YOLOv8** (detector, COCO-pretrained weights): [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
* **ResNet-18** pretrained on ImageNet from **torchvision**: K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
* **Optuna** hyperparameter search: T. Akiba et al., KDD 2019.
* **PyTorch**, scikit-learn, pandas, NumPy, Matplotlib, seaborn.
* Course: Deep Learning, University of Washington (Prof. Jimin Kim; TA Hariharan Karuppiah). The training loop and notebook structure follow the course labs.
