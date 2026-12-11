"""
Entry point: reproduce the whole project.

    python src/main.py --steps all            # everything below, in order
    python src/main.py --steps data           # download La Liga frames, cut player crops, automatic club labels, YOLO files
    python src/main.py --steps classifiers    # train + evaluate MLP, CNN, CNN tuned (Optuna), ResNet-18
    python src/main.py --steps yolo           # fine-tune + evaluate YOLOv8n
    python src/main.py --steps pipeline       # YOLO + club classifier, with vs. without YOLO

Options: --optuna runs the hyperparameter search again (otherwise the best settings in config.py are used).
Needs a GPU for training (about 2 hours in total on a T4). The frames need SoccerNet access (see README.md).
Results are written to results/, trained weights to checkpoints/.
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import utils
from model import ColorMLP, CNNModel, ClubResNet, load_club_classifier, load_detector


def step_data(args):
    games = json.load(open(args.games)) if args.games else utils.list_games()
    print({split: len(g) for split, g in games.items()}, "La Liga games")
    if not args.skip_download:
        utils.download_games(games)

    boxes = utils.add_subsets(utils.read_boxes(games))
    print("Images:", boxes.groupby(['game', 'image']).ngroups, " Boxes:", len(boxes))

    images, crops = utils.build_crops_and_yolo_data(boxes)
    crops = utils.label_clubs(crops, images, swap_games = args.swap_games)
    crops, images, club_names = utils.keep_known_clubs(crops, images)
    print(len(club_names), "clubs:", club_names)

    os.makedirs(config.DATA_DIR, exist_ok = True)
    np.save(config.CROPS_FILE, images)
    crops.to_csv(config.CROPS_TABLE, index = False)
    print("Saved", len(crops), "crops to", config.DATA_DIR)


def load_crops():
    crops = pd.read_csv(config.CROPS_TABLE)
    images = np.load(config.CROPS_FILE)
    club_names = crops.drop_duplicates('target').sort_values('target').club.tolist()
    return crops, images, club_names


def step_classifiers(args, device):
    crops, images, club_names = load_crops()
    num_clubs = len(club_names)
    sets = {name: utils.subset_arrays(crops, images, name) for name in ['train', 'validation', 'seen_test', 'test']}
    (train_images, train_targets), (validation_images, validation_targets) = sets['train'], sets['validation']
    tensors = {name: utils.to_tensor_images(sets[name][0]) for name in sets}
    targets = {name: torch.from_numpy(sets[name][1]).long() for name in sets}
    loss_func = torch.nn.CrossEntropyLoss(weight = utils.class_weights(train_targets, num_clubs, device))
    mean, std = utils.channel_stats(train_images)

    def fit(model, settings, inputs, augment):
        torch.manual_seed(config.SEED)
        optimizer = torch.optim.Adam(model.parameters(), lr = settings['learning_rate'], weight_decay = settings['weight_decay'])
        return utils.train_model(model, optimizer, loss_func, inputs['train'], targets['train'], inputs['validation'],
                                 targets['validation'], settings['epochs'], settings['batchsize'], device, augment)

    histories, models, inputs_of = {}, {}, {}

    # Model 1: MLP on color histograms (baseline)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(utils.color_features(train_images))
    mlp_inputs = {name: torch.from_numpy(scaler.transform(utils.color_features(sets[name][0]))).float() for name in sets}
    torch.manual_seed(config.SEED)
    models['MLP on jersey colors'] = ColorMLP(256, config.MLP['hidden1'], config.MLP['hidden2'], num_clubs, config.MLP['dropout']).to(device)
    histories['MLP on jersey colors'] = fit(models['MLP on jersey colors'], config.MLP, mlp_inputs, augment = False)
    inputs_of['MLP on jersey colors'] = mlp_inputs

    # Model 2: our CNN with default settings
    torch.manual_seed(config.SEED)
    c = config.CNN
    models['CNN from scratch'] = CNNModel(num_clubs, mean, std, c['channels'], c['conv_dropout'], c['fc_dropout']).to(device)
    histories['CNN from scratch'] = fit(models['CNN from scratch'], c, tensors, augment = True)
    inputs_of['CNN from scratch'] = tensors

    # Model 3: our CNN with settings found by Optuna
    tuned = dict(config.CNN_TUNED)
    if args.optuna:
        tuned.update(run_optuna(num_clubs, mean, std, tensors, targets, loss_func, device))
    torch.manual_seed(config.SEED)
    models['CNN tuned with Optuna'] = CNNModel(num_clubs, mean, std, tuned['channels'], tuned['conv_dropout'], tuned['fc_dropout']).to(device)
    histories['CNN tuned with Optuna'] = fit(models['CNN tuned with Optuna'], tuned, tensors, augment = True)
    inputs_of['CNN tuned with Optuna'] = tensors

    # Model 4: ResNet-18 transfer learning
    torch.manual_seed(config.SEED)
    models['ResNet-18 transfer learning'] = ClubResNet(num_clubs, pretrained = not args.no_pretrained).to(device)
    histories['ResNet-18 transfer learning'] = fit(models['ResNet-18 transfer learning'], config.RESNET, tensors, augment = True)
    inputs_of['ResNet-18 transfer learning'] = tensors

    # Results table (Q1)
    majority = np.bincount(train_targets).argmax()
    rows = [{'Model': 'Majority class (always the most common club)',
             **{f'{label} accuracy (%)': 100 * (sets[name][1] == majority).mean()
                for name, label in [('validation', 'Validation'), ('seen_test', 'Seen-match'), ('test', 'Unseen-match')]}}]
    for name, model in models.items():
        row = {'Model': name}
        for subset_name, label in [('validation', 'Validation'), ('seen_test', 'Seen-match'), ('test', 'Unseen-match')]:
            pred = torch.argmax(utils.predict(model, inputs_of[name][subset_name], device), dim = 1).numpy()
            row[f'{label} accuracy (%)'] = 100 * (pred == sets[subset_name][1]).mean()
            if subset_name != 'validation':
                row[f'{label} macro F1'] = utils.macro_f1(sets[subset_name][1], pred)
        rows.append(row)
    results = pd.DataFrame(rows).round(3)
    os.makedirs(config.RESULTS_DIR, exist_ok = True)
    results.to_csv(os.path.join(config.RESULTS_DIR, 'club_results.csv'), index = False)
    print(results.to_string())

    # The best image model on VALIDATION accuracy is saved as the club classifier
    image_models = results[results.Model.isin(['CNN from scratch', 'CNN tuned with Optuna', 'ResNet-18 transfer learning'])]
    best = image_models.sort_values('Validation accuracy (%)').Model.iloc[-1]
    print("Best classifier on validation:", best)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok = True)
    if best == 'ResNet-18 transfer learning':
        torch.save(models[best].state_dict(), config.CLASSIFIER_CHECKPOINT)
    else:
        torch.save(models[best].state_dict(), os.path.join(config.CHECKPOINT_DIR, 'club_classifier_cnn.pt'))
        torch.save(models['ResNet-18 transfer learning'].state_dict(), config.CLASSIFIER_CHECKPOINT)
        print("Note: the demo uses the ResNet-18 checkpoint; the best CNN was saved as club_classifier_cnn.pt")


def run_optuna(num_clubs, mean, std, tensors, targets, loss_func, device):
    import optuna

    def objective(trial):
        s = dict(learning_rate = trial.suggest_float('learning_rate', 1e-4, 3e-3, log = True),
                 weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log = True),
                 batchsize = trial.suggest_categorical('batchsize', [64, 128, 256]),
                 channels = trial.suggest_categorical('channels', [16, 32, 48]),
                 conv_dropout = trial.suggest_float('conv_dropout', 0.0, 0.5),
                 fc_dropout = trial.suggest_float('fc_dropout', 0.0, 0.6))
        torch.manual_seed(config.SEED)
        model = CNNModel(num_clubs, mean, std, s['channels'], s['conv_dropout'], s['fc_dropout']).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr = s['learning_rate'], weight_decay = s['weight_decay'])
        best = 0
        for epoch in range(config.OPTUNA['trial_epochs']):
            _, _, validation_accuracy = utils.train_model(model, optimizer, loss_func, tensors['train'], targets['train'],
                                                          tensors['validation'], targets['validation'], 1, s['batchsize'],
                                                          device, augment = True, verbose = False)
            best = max(best, validation_accuracy)
            trial.report(validation_accuracy, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return best

    study = optuna.create_study(direction = 'maximize', sampler = optuna.samplers.TPESampler(seed = config.SEED),
                                pruner = optuna.pruners.MedianPruner(n_startup_trials = 3, n_warmup_steps = 1))
    study.optimize(objective, n_trials = config.OPTUNA['n_trials'])
    study.trials_dataframe().to_csv(os.path.join(config.RESULTS_DIR, 'optuna_trials.csv'), index = False)
    print("Best hyperparameters:", study.best_params)
    return study.best_params


def step_yolo(args):
    from ultralytics import YOLO
    data_yaml = utils.write_yolo_yaml()
    y = config.YOLO
    project = os.path.join(config.RESULTS_DIR, 'yolo_runs')
    run_dir = os.path.join(project, 'laliga')
    last = os.path.join(run_dir, 'weights', 'last.pt')
    results_file = os.path.join(run_dir, 'results.csv')
    if os.path.exists(results_file) and len(pd.read_csv(results_file)) >= y['epochs']:
        print("Finished training found:", run_dir)
    elif os.path.exists(last):
        YOLO(last).train(resume = True)       # continue after an interruption
    else:
        YOLO(y['model']).train(data = data_yaml, epochs = y['epochs'], batch = y['batchsize'], imgsz = y['image_size'],
                               seed = config.SEED, project = project, name = 'laliga', exist_ok = True)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok = True)
    import shutil
    shutil.copy(os.path.join(run_dir, 'weights', 'best.pt'), config.DETECTOR_CHECKPOINT)

    metrics = YOLO(config.DETECTOR_CHECKPOINT).val(data = data_yaml, split = 'test', imgsz = y['image_size'], batch = y['batchsize'],
                                                   project = project, name = 'laliga_test', exist_ok = True)
    table = []
    for i, c in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        table.append({'class': config.DETECTION_CLASSES[c], 'precision (%)': round(100 * p, 1), 'recall (%)': round(100 * r, 1),
                      'mAP@0.5 (%)': round(100 * ap50, 1), 'mAP@0.5:0.95 (%)': round(100 * ap, 1)})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(config.RESULTS_DIR, 'yolo_test_results.csv'), index = False)
    print(table.to_string(), "\nYOLO test mAP@0.5:", round(100 * metrics.box.map50, 2), "%")


def step_pipeline(args, device):
    crops, _, club_names = load_crops()
    club_model = load_club_classifier(config.CLASSIFIER_CHECKPOINT, len(club_names), device)
    detector = load_detector(config.DETECTOR_CHECKPOINT)
    pipeline = utils.compare_with_without_yolo(crops, club_model, detector, {c: i for i, c in enumerate(club_names)}, device)
    table = utils.summarize_pipeline(pipeline)
    table.to_csv(os.path.join(config.RESULTS_DIR, 'pipeline_results.csv'), index = False)
    print(table.to_string())


def main():
    parser = argparse.ArgumentParser(description = "Who's on Which Team? Player detection and club identification in La Liga")
    parser.add_argument('--steps', default = 'all', help = 'all, or a comma-separated list of: data, classifiers, yolo, pipeline')
    parser.add_argument('--optuna', action = 'store_true', help = 'run the Optuna search again instead of using config.CNN_TUNED')
    parser.add_argument('--skip-download', action = 'store_true', help = 'frames are already in data/soccernet_v3')
    parser.add_argument('--games', default = None, help = 'optional JSON file {"train": [...], "valid": [...], "test": [...]} of games')
    parser.add_argument('--swap-games', nargs = '*', default = [], help = 'game names whose two clubs should be swapped after checking the labels')
    parser.add_argument('--no-pretrained', action = 'store_true', help = 'ResNet-18 without ImageNet weights (only for offline tests)')
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    steps = ['data', 'classifiers', 'yolo', 'pipeline'] if args.steps == 'all' else args.steps.split(',')
    if 'data' in steps:
        step_data(args)
    if 'classifiers' in steps:
        step_classifiers(args, device)
    if 'yolo' in steps:
        step_yolo(args)
    if 'pipeline' in steps:
        step_pipeline(args, device)


if __name__ == '__main__':
    main()
