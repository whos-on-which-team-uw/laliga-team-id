"""
All settings of the project in one place: paths, data split, hyperparameters and model links.

The values are the ones used for the reported results (see README.md, "Results").
"""

import os

# --------------------------------------------------------------------------------------
# Paths (relative to the repository root)
# --------------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT, 'data')
FRAMES_DIR = os.path.join(DATA_DIR, 'soccernet_v3')      # SoccerNet-v3 labels + frames (downloaded)
YOLO_DIR = os.path.join(DATA_DIR, 'yolo_data')           # frames in YOLO format (created)
CROPS_FILE = os.path.join(DATA_DIR, 'laliga_crops.npy')  # player crops (created)
CROPS_TABLE = os.path.join(DATA_DIR, 'laliga_crops.csv') # one row per crop: game, box, club label, split (created)

CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints')
CLASSIFIER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, 'club_classifier.pt')   # ResNet-18 club classifier
DETECTOR_CHECKPOINT = os.path.join(CHECKPOINT_DIR, 'yolo_best.pt')           # fine-tuned YOLOv8n

RESULTS_DIR = os.path.join(ROOT, 'results')

# --------------------------------------------------------------------------------------
# Pre-trained models (Google Drive, public links)
# --------------------------------------------------------------------------------------
CLASSIFIER_DRIVE_ID = '1Ncel4WSPDct73c2mZ8bDUiUuALU0H1TX'   # club_classifier.pt
DETECTOR_DRIVE_ID = '1GOXW8Zt-OvzItpk1yycz_3ECT-sQNB1V'     # yolo best.pt

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
LEAGUE = 'spain_laliga'          # 79 games: official SoccerNet split train 54 / valid 12 / test 13
SEED = 55                        # every random step (split, weights, Optuna, YOLO) uses this seed
SEEN_TEST_FRACTION = 0.15        # share of the action groups of each TRAINING game held out as "seen_test"
MIN_CROP_HEIGHT = 24             # players smaller than this (pixels) are skipped
CROP_HEIGHT, CROP_WIDTH = 96, 48 # player crops keep a 2:1 shape
YOLO_IMAGE_LONG_SIDE = 1280      # frames are resized to this long side when written for YOLO

# The 18 clubs of the training games, in the order of the classifier's outputs
# (most training crops first). The pre-trained classifier uses exactly this order.
CLUB_NAMES = ['Real Madrid', 'Barcelona', 'Atl. Madrid', 'Malaga', 'Valencia', 'Betis', 'Eibar',
              'Celta Vigo', 'Real Sociedad', 'Ath Bilbao', 'Villarreal', 'Granada CF', 'Gijon',
              'Dep. La Coruna', 'Las Palmas', 'Leganes', 'Espanyol', 'Sevilla']

DETECTION_CLASSES = ['player', 'goalkeeper', 'referee', 'ball']

# --------------------------------------------------------------------------------------
# Club classifiers (Part 1). All use Adam, cross-entropy with class weights
# (inverse class frequency) and early stopping on validation accuracy.
# --------------------------------------------------------------------------------------
MLP = dict(hidden1 = 128, hidden2 = 64, dropout = 0.3,
           learning_rate = 1e-3, weight_decay = 1e-4, epochs = 30, batchsize = 256)

CNN = dict(channels = 32, conv_dropout = 0.3, fc_dropout = 0.5,
           learning_rate = 1e-3, weight_decay = 1e-4, epochs = 20, batchsize = 128)

# Optuna search (TPE sampler + median pruner): 12 trials x 5 epochs, objective = best validation accuracy
OPTUNA = dict(n_trials = 12, trial_epochs = 5)

# Best settings found by our Optuna search (validation accuracy 50.3 % after 5 epochs);
# used when main.py runs without --optuna
CNN_TUNED = dict(channels = 48, conv_dropout = 0.38272258679749105, fc_dropout = 0.2122495719084256,
                 learning_rate = 0.00025981832799013065, weight_decay = 6.059444416905463e-05,
                 epochs = 20, batchsize = 256)

# ResNet-18 pretrained on ImageNet, fine-tuned end to end; crops are enlarged to 192 x 96 inside the model
RESNET = dict(learning_rate = 1e-4, weight_decay = 1e-4, epochs = 8, batchsize = 128)

# --------------------------------------------------------------------------------------
# Detector (Part 2): YOLOv8n pretrained on COCO, fine-tuned on La Liga frames
# --------------------------------------------------------------------------------------
YOLO = dict(model = 'yolov8n.pt', epochs = 25, batchsize = 16, image_size = 960)

# --------------------------------------------------------------------------------------
# Full pipeline (Part 3)
# --------------------------------------------------------------------------------------
MATCH_IOU = 0.5          # a YOLO box "finds" a real player when they overlap with IoU >= 0.5
DEMO_CONFIDENCE = 0.25   # minimum YOLO confidence in the demo
