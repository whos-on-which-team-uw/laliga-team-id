"""
Helper functions: data download and preparation, automatic club labels, training loop,
metrics and the full detection + classification pipeline.
"""

import os
import io
import re
import copy
import json
import zipfile

import numpy as np
import pandas as pd
import torch
import tqdm
from PIL import Image

import config


# ======================================================================================
# 1. Data: download, boxes, splits, crops, YOLO files
# ======================================================================================

ROLE_OF_CLASS = {'Player team left': 'player', 'Player team right': 'player',
                 'Goalkeeper team left': 'goalkeeper', 'Goalkeeper team right': 'goalkeeper',
                 'Main referee': 'referee', 'Side referee': 'referee', 'Ball': 'ball'}

GAME_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2} - \d{2}-\d{2} (.+?) \d+ - \d+ (.+)$')


def list_games(league = config.LEAGUE):
    """Games of one league in the official SoccerNet-v3 split: {'train': [...], 'valid': [...], 'test': [...]}."""
    from SoccerNet.utils import getListGames
    return {split: [g for g in getListGames(split, task = 'frames') if g.startswith(league)]
            for split in ['train', 'valid', 'test']}


def download_games(games, frames_dir = config.FRAMES_DIR):
    """Download Labels-v3.json + Frames-v3.zip of every game. The frames need a SoccerNet NDA and a
    Hugging Face read token (log in first with `hf auth login`). Finished games are skipped."""
    from SoccerNet.Downloader import SoccerNetDownloader
    downloader = SoccerNetDownloader(LocalDirectory = frames_dir)
    for split, split_games in games.items():
        for game in tqdm.tqdm(split_games, desc = 'download ' + split):
            if not os.path.exists(os.path.join(frames_dir, game, 'Frames-v3.zip')):
                downloader.downloadGame(game = game, files = ['Labels-v3.json', 'Frames-v3.zip'], spl = split)


def read_boxes(games, frames_dir = config.FRAMES_DIR):
    """One row per box of every image (actions and replays) with its role, team side and half."""
    rows = []
    for split, split_games in games.items():
        for game in split_games:
            labels = json.load(open(os.path.join(frames_dir, game, 'Labels-v3.json')))
            for image_type in ['actions', 'replays']:
                for image_name, annotation in labels[image_type].items():
                    meta = annotation['imageMetadata']
                    for box in annotation['bboxes']:
                        if box['class'] not in ROLE_OF_CLASS:
                            continue
                        p = box['points']
                        rows.append({'split': split, 'game': game.split('/')[-1], 'game_path': game,
                                     'image': image_name, 'group': image_name[:-4].split('_')[0],  # "7.png", "7_1.png" -> "7"
                                     'image_type': image_type, 'width': meta['width'], 'height': meta['height'],
                                     'half': meta.get('half'), 'role': ROLE_OF_CLASS[box['class']],
                                     'side': 'left' if 'left' in box['class'] else 'right' if 'right' in box['class'] else None,
                                     'x1': min(p['x1'], p['x2']), 'y1': min(p['y1'], p['y2']),
                                     'x2': max(p['x1'], p['x2']), 'y2': max(p['y1'], p['y2'])})
    return pd.DataFrame(rows)


def add_subsets(boxes, fraction = config.SEEN_TEST_FRACTION, seed = config.SEED):
    """subset = train / validation / test (official games) and seen_test: 15 % of the action groups
    (an action image + its replays) of every TRAINING game, held out to test on matches seen in training."""
    rng = np.random.default_rng(seed)
    held_out = set()
    for game, game_boxes in boxes[boxes.split == 'train'].groupby('game'):
        groups = game_boxes.group.unique()
        for g in rng.choice(groups, max(1, round(fraction * len(groups))), replace = False):
            held_out.add((game, g))
    boxes = boxes.copy()
    boxes['subset'] = boxes.split.map({'train': 'train', 'valid': 'validation', 'test': 'test'})
    boxes.loc[[(g, a) in held_out for g, a in zip(boxes.game, boxes.group)], 'subset'] = 'seen_test'
    return boxes


def load_frame(game_path, image_name, frames_dir = config.FRAMES_DIR):
    with zipfile.ZipFile(os.path.join(frames_dir, game_path, 'Frames-v3.zip')) as z:
        return Image.open(io.BytesIO(z.read(image_name))).convert('RGB')


def build_crops_and_yolo_data(boxes, frames_dir = config.FRAMES_DIR, yolo_dir = config.YOLO_DIR):
    """One pass over all frames:
    1. cut every outfield player (at least MIN_CROP_HEIGHT pixels tall) as a (96, 48, 3) crop
    2. write each frame + its labels in YOLO format (seen_test images are not used by YOLO)
    Returns (crops as uint8 array, table with one row per crop)."""
    yolo_split = {'train': 'train', 'validation': 'val', 'test': 'test'}
    class_to_num = {name: i for i, name in enumerate(config.DETECTION_CLASSES)}
    for folder in ['train', 'val', 'test']:
        os.makedirs(os.path.join(yolo_dir, 'images', folder), exist_ok = True)
        os.makedirs(os.path.join(yolo_dir, 'labels', folder), exist_ok = True)

    crop_list, crop_rows = [], []
    for game_path, game_boxes in tqdm.tqdm(boxes.groupby('game_path'), desc = 'frames'):
        with zipfile.ZipFile(os.path.join(frames_dir, game_path, 'Frames-v3.zip')) as z:
            for image_name, image_boxes in game_boxes.groupby('image'):
                frame = Image.open(io.BytesIO(z.read(image_name))).convert('RGB')
                first = image_boxes.iloc[0]

                players = image_boxes[(image_boxes.role == 'player') & (image_boxes.y2 - image_boxes.y1 >= config.MIN_CROP_HEIGHT)]
                for index, b in players.iterrows():
                    crop_list.append(np.array(frame.crop((b.x1, b.y1, b.x2, b.y2)).resize((config.CROP_WIDTH, config.CROP_HEIGHT))))
                    crop_rows.append(index)

                if first.subset in yolo_split:
                    name = first.game.replace(' ', '_') + '_' + image_name[:-4]
                    scale = config.YOLO_IMAGE_LONG_SIDE / max(frame.size)
                    frame.resize((round(frame.size[0] * scale), round(frame.size[1] * scale))).save(
                        os.path.join(yolo_dir, 'images', yolo_split[first.subset], name + '.jpg'), quality = 90)
                    with open(os.path.join(yolo_dir, 'labels', yolo_split[first.subset], name + '.txt'), 'w') as f:
                        for _, b in image_boxes.iterrows():
                            f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(class_to_num[b.role],
                                    (b.x1 + b.x2) / 2 / b.width, (b.y1 + b.y2) / 2 / b.height,
                                    (b.x2 - b.x1) / b.width, (b.y2 - b.y1) / b.height))

    write_yolo_yaml(yolo_dir)
    return np.stack(crop_list), boxes.loc[crop_rows].reset_index(drop = True)


def write_yolo_yaml(yolo_dir = config.YOLO_DIR):
    path = os.path.join(yolo_dir, 'data.yaml')
    with open(path, 'w') as f:
        f.write("path: " + yolo_dir + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, name in enumerate(config.DETECTION_CLASSES):
            f.write("  " + str(i) + ": " + name + "\n")
    return path


# ======================================================================================
# 2. Automatic club labels
# ======================================================================================

def shirt_color(image):
    """Hue/saturation histogram of the torso area of a crop (used only to name the kits)."""
    hsv = np.array(Image.fromarray(image).convert('HSV').resize((32, 64)))
    shirt = hsv[12:36, 8:24]
    hist, _, _ = np.histogram2d(shirt[..., 0].ravel(), shirt[..., 1].ravel(), bins = 16, range = [[0, 256], [0, 256]])
    return hist.ravel() / hist.sum()


def label_clubs(crops, images, swap_games = (), max_iterations = 20):
    """SoccerNet-v3 labels players as team left / right, not by club. We turn this into club names:
    1. kit A = the team on the left in the 1st half (= on the right in the 2nd half), kit B = the other team
    2. the game name gives the home and away clubs; for each game we decide whether kit A is home or away so that
       every club's kit colors are as consistent as possible over all its games (repeated until nothing changes)
    swap_games: names of games whose two clubs should be swapped after a visual check."""
    crops = crops.copy()
    crops['home'] = [GAME_PATTERN.match(g).group(1) for g in crops.game]
    crops['away'] = [GAME_PATTERN.match(g).group(2) for g in crops.game]
    colors = np.array([shirt_color(image) for image in tqdm.tqdm(images, desc = 'shirt colors')])

    half = pd.to_numeric(crops.half, errors = 'coerce')
    crops['kit'] = np.where((crops.side == 'left') == (half == 1), 'A', 'B')
    crops.loc[half.isna(), 'kit'] = None

    game_info = {}
    for game, game_crops in crops.dropna(subset = ['kit']).groupby('game'):
        game_info[game] = {'home': game_crops.home.iloc[0], 'away': game_crops.away.iloc[0],
                           'A': colors[game_crops.index[game_crops.kit == 'A']].mean(axis = 0),
                           'B': colors[game_crops.index[game_crops.kit == 'B']].mean(axis = 0)}

    kit_A_is_home = {game: True for game in game_info}
    for iteration in range(max_iterations):
        club_colors = {}
        for game, info in game_info.items():
            club_colors.setdefault(info['home'], []).append(info['A'] if kit_A_is_home[game] else info['B'])
            club_colors.setdefault(info['away'], []).append(info['B'] if kit_A_is_home[game] else info['A'])
        club_colors = {club: np.mean(c, axis = 0) for club, c in club_colors.items()}

        changes = 0
        for game, info in game_info.items():
            home, away = club_colors[info['home']], club_colors[info['away']]
            decision = (np.abs(info['A'] - home).sum() + np.abs(info['B'] - away).sum() <=
                        np.abs(info['A'] - away).sum() + np.abs(info['B'] - home).sum())
            if decision != kit_A_is_home[game]:
                kit_A_is_home[game] = decision
                changes += 1
        print("Labels: iteration", iteration, "- games changed:", changes)
        if changes == 0:
            break

    for game in swap_games:
        kit_A_is_home[game] = not kit_A_is_home[game]

    def club_of(game, kit, home, away):
        if game not in kit_A_is_home or kit is None:
            return None
        return (home if kit_A_is_home[game] else away) if kit == 'A' else (away if kit_A_is_home[game] else home)

    crops['club'] = [club_of(g, k, h, a) for g, k, h, a in zip(crops.game, crops.kit, crops.home, crops.away)]
    return crops


def keep_known_clubs(crops, images):
    """The classifier can only name clubs that appear in the training games: crops of other clubs are left out.
    Clubs are numbered by their number of training crops (most first), like config.CLUB_NAMES."""
    club_names = crops[crops.subset == 'train'].club.value_counts().index.tolist()
    known = crops.club.isin(club_names).to_numpy()
    crops = crops[known].reset_index(drop = True)
    crops['target'] = crops.club.map({club: i for i, club in enumerate(club_names)})
    return crops, images[known], club_names


def subset_arrays(crops, images, name):
    mask = (crops.subset == name).to_numpy()
    return images[mask], crops.target[mask].to_numpy()


def to_tensor_images(images):
    """(N, 96, 48, 3) uint8 -> (N, 3, 96, 48) uint8 tensor (the models normalize it themselves)."""
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


def color_features(images):
    """Baseline input: hue (8) x saturation (4) x value (4) histogram of the shirt area + of the whole crop = 256 numbers."""
    features = []
    for image in images:
        hsv = np.array(Image.fromarray(image).convert('HSV')).reshape(config.CROP_HEIGHT, config.CROP_WIDTH, 3)
        parts = [hsv[18:54, 12:36].reshape(-1, 3), hsv.reshape(-1, 3)]
        hists = [np.histogramdd(p, bins = (8, 4, 4), range = [[0, 256]] * 3)[0].ravel() for p in parts]
        features.append(np.concatenate([h / h.sum() for h in hists]))
    return np.array(features)


def channel_stats(images, chunk = 10_000_000):
    """Mean and std of each color channel (0-1 scale), computed in chunks to save memory."""
    pixels = images.reshape(-1, 3)
    total, total_squared = np.zeros(3), np.zeros(3)
    for start in range(0, len(pixels), chunk):
        part = pixels[start:start + chunk].astype(np.float64) / 255.0
        total += part.sum(axis = 0)
        total_squared += (part ** 2).sum(axis = 0)
    mean = total / len(pixels)
    return mean, np.sqrt(total_squared / len(pixels) - mean ** 2)


def class_weights(targets, num_classes, device):
    """Inverse class frequency: a mistake on a rare club costs more than one on Real Madrid."""
    counts = np.bincount(targets, minlength = num_classes)
    return torch.tensor(len(targets) / (num_classes * np.maximum(counts, 1)), dtype = torch.float32).to(device)


# ======================================================================================
# 3. Training and evaluation
# ======================================================================================

def predict(model, inputs, device, batchsize = 512):
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in torch.split(inputs, batchsize):
            outputs.append(model(batch.to(device)).cpu())
    return torch.cat(outputs)


def accuracy(model, inputs, targets, device):
    return (torch.argmax(predict(model, inputs, device), dim = 1).numpy() == targets).mean()


def train_model(model, optimizer, loss_func, train_inputs, train_targets, validation_inputs, validation_targets,
                epochs, batchsize, device, augment = False, verbose = True):
    """Mini-batch training (same steps as the course labs) with early stopping: the weights of the epoch with
    the best validation accuracy are kept. augment = True mirrors a random half of each image batch.
    Returns (train_loss_list, validation_accuracy_list, best validation accuracy)."""
    train_loss_list, validation_accuracy_list = [], np.zeros(epochs)
    best_accuracy, best_state = -1, None

    for epoch in tqdm.trange(epochs, disable = not verbose):
        model.train()
        order = torch.randperm(train_inputs.size(0))
        for batch_inputs, batch_targets in zip(torch.split(train_inputs[order], batchsize), torch.split(train_targets[order], batchsize)):
            batch_inputs = batch_inputs.to(device)
            if augment:
                flip = torch.rand(batch_inputs.size(0), device = device) < 0.5
                batch_inputs[flip] = torch.flip(batch_inputs[flip], dims = [3])
            optimizer.zero_grad()
            loss = loss_func(model(batch_inputs), batch_targets.to(device))
            train_loss_list.append(loss.item())
            loss.backward()
            optimizer.step()

        validation_accuracy_list[epoch] = accuracy(model, validation_inputs, validation_targets.numpy(), device)
        if validation_accuracy_list[epoch] > best_accuracy:
            best_accuracy, best_state = validation_accuracy_list[epoch], copy.deepcopy(model.state_dict())
        if verbose:
            print("Train Epoch: {} \tLoss: {:.6f} \tValidation Accuracy: {:.2f}%".format(epoch, loss.item(), 100 * validation_accuracy_list[epoch]))

    model.load_state_dict(best_state)
    return train_loss_list, validation_accuracy_list, best_accuracy


def macro_f1(targets, predictions):
    """Macro F1 over the clubs that actually appear in this test set."""
    from sklearn.metrics import f1_score
    return f1_score(targets, predictions, labels = np.unique(targets), average = 'macro')


# ======================================================================================
# 4. Full pipeline: YOLO -> crops -> club classifier
# ======================================================================================

def iou(a, b):
    """Intersection over Union between every box in a (n, 4) and every box in b (m, 4), boxes as x1 y1 x2 y2."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return intersection / (area_a[:, None] + area_b[None, :] - intersection)


def crop_players(frame, xyxy_boxes):
    """Cut boxes from a PIL frame as (N, 3, 96, 48) uint8 tensor, the same crops as in training."""
    crops = [np.array(frame.crop(tuple(float(v) for v in b)).resize((config.CROP_WIDTH, config.CROP_HEIGHT))) for b in xyxy_boxes]
    return to_tensor_images(np.stack(crops))


def club_probabilities(model, frame, xyxy_boxes, device):
    return torch.softmax(predict(model, crop_players(frame, xyxy_boxes), device), dim = 1).numpy()


def decide_clubs(probabilities, match_clubs = None):
    """Per player: the most likely club. With match_clubs (the two clubs playing): the more likely of those two."""
    if match_clubs is None:
        return probabilities.argmax(axis = 1)
    two = np.array(match_clubs)
    return two[probabilities[:, two].argmax(axis = 1)]


def detect(detector, frame, image_size = config.YOLO['image_size'], confidence = config.DEMO_CONFIDENCE):
    """YOLO boxes (x1 y1 x2 y2), class numbers and confidences for one PIL frame."""
    result = detector(frame, imgsz = image_size, conf = confidence, verbose = False)[0]
    return (result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int),
            result.boxes.conf.cpu().numpy())


def compare_with_without_yolo(crops, club_model, detector, club_to_num, device, subsets = ('seen_test', 'test')):
    """For every real player box of a known club: club prediction from the hand-drawn box (without YOLO) and from
    the best-overlapping YOLO player box (with YOLO; missed if IoU < MATCH_IOU), per player and with known match clubs."""
    player_class = config.DETECTION_CLASSES.index('player')
    rows = []
    for subset_name in subsets:
        subset_crops = crops[crops.subset == subset_name]
        for (game_path, image_name), players in tqdm.tqdm(subset_crops.groupby(['game_path', 'image']), desc = subset_name):
            frame = load_frame(game_path, image_name)
            true_xyxy = players[['x1', 'y1', 'x2', 'y2']].to_numpy()
            home, away = players.home.iloc[0], players.away.iloc[0]
            match_clubs = (club_to_num[home], club_to_num[away]) if home in club_to_num and away in club_to_num else None

            probabilities = club_probabilities(club_model, frame, true_xyxy, device)
            no_yolo, no_yolo_known = decide_clubs(probabilities), decide_clubs(probabilities, match_clubs)

            xyxy, classes, _ = detect(detector, frame, confidence = 0.25)
            yolo_xyxy = xyxy[classes == player_class]
            found = np.zeros(len(players), dtype = bool)
            with_yolo, with_yolo_known = np.full(len(players), -1), np.full(len(players), -1)
            if len(yolo_xyxy) > 0:
                overlap = iou(true_xyxy, yolo_xyxy)
                found = overlap.max(axis = 1) >= config.MATCH_IOU
                if found.any():
                    p = club_probabilities(club_model, frame, yolo_xyxy[overlap.argmax(axis = 1)[found]], device)
                    with_yolo[found], with_yolo_known[found] = decide_clubs(p), decide_clubs(p, match_clubs)

            for k, target in enumerate(players.target.to_numpy()):
                rows.append({'subset': subset_name, 'both_clubs_known': match_clubs is not None, 'target': target,
                             'no_yolo': no_yolo[k], 'no_yolo_known': no_yolo_known[k], 'found': found[k],
                             'with_yolo': with_yolo[k], 'with_yolo_known': with_yolo_known[k]})
    return pd.DataFrame(rows)


def summarize_pipeline(pipeline):
    def summary(rows, known):
        s = '_known' if known else ''
        return {'players': len(rows),
                'Without YOLO: club accuracy (%)': 100 * (rows['no_yolo' + s] == rows.target).mean(),
                'YOLO detection recall (%)': 100 * rows.found.mean(),
                'With YOLO: club accuracy on found players (%)': 100 * (rows['with_yolo' + s] == rows.target)[rows.found].mean(),
                'With YOLO: end to end (%)': 100 * (rows['with_yolo' + s] == rows.target).mean()}
    table = []
    for subset_name, label in [('seen_test', 'seen matches'), ('test', 'unseen matches')]:
        rows = pipeline[pipeline.subset == subset_name]
        known_rows = rows[rows.both_clubs_known]
        table.append({'test set': label, 'decision': 'per player', **summary(rows, False)})
        table.append({'test set': label + ' (both clubs known)', 'decision': 'per player', **summary(known_rows, False)})
        table.append({'test set': label + ' (both clubs known)', 'decision': 'known match clubs', **summary(known_rows, True)})
    return pd.DataFrame(table).round(1)
