"""
Demo: detect players, goalkeepers, referees and the ball, and name each player's club.

    python demo/demo.py                                   # every image in demo/samples/
    python demo/demo.py --input my_frame.jpg              # one image (or a folder)
    python demo/demo.py --clubs "Real Madrid,Malaga"      # optional: the two clubs playing

The two trained models are downloaded to checkpoints/ on the first run (Google Drive links in src/config.py).

Two kinds of input images:
* a full broadcast frame (wider than tall): YOLO finds everyone, the club classifier names each player's club
* a single player crop (taller than wide): only the club classifier runs (top-3 clubs)

Output in results/demo/: an annotated copy of every image and predictions.csv (one row per box or crop).
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import config
import utils
from model import load_club_classifier, load_detector

IMAGE_TYPES = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
ROLE_COLORS = {'player': (255, 215, 0), 'goalkeeper': (50, 205, 50), 'referee': (255, 0, 255), 'ball': (255, 40, 40)}


def download_checkpoints():
    """Download the trained models from Google Drive if they are not in checkpoints/ yet."""
    os.makedirs(config.CHECKPOINT_DIR, exist_ok = True)
    for path, drive_id in [(config.CLASSIFIER_CHECKPOINT, config.CLASSIFIER_DRIVE_ID),
                           (config.DETECTOR_CHECKPOINT, config.DETECTOR_DRIVE_ID)]:
        if not os.path.exists(path):
            import gdown
            print("Downloading", os.path.basename(path), "...")
            gdown.download(id = drive_id, output = path, quiet = False)


def font(size):
    try:
        return ImageFont.load_default(size = size)
    except TypeError:            # older Pillow
        return ImageFont.load_default()


def label(draw, xy, text, color, size):
    x, y = xy
    f = font(size)
    left, top, right, bottom = draw.textbbox((x, y), text, font = f)
    y = max(0, y - (bottom - top) - 4)
    draw.rectangle([x, y, x + (right - left) + 6, y + (bottom - top) + 4], fill = color)
    draw.text((x + 3, y), text, fill = (0, 0, 0), font = f)


def run_on_frame(image, name, detector, club_model, match_clubs, device, rows):
    xyxy, classes, confidences = utils.detect(detector, image)
    player = config.DETECTION_CLASSES.index('player')
    clubs, club_conf = {}, {}
    if (classes == player).any():
        probabilities = utils.club_probabilities(club_model, image, xyxy[classes == player], device)
        chosen = utils.decide_clubs(probabilities, match_clubs)
        for k, i in enumerate(np.where(classes == player)[0]):
            clubs[i], club_conf[i] = config.CLUB_NAMES[chosen[k]], probabilities[k, chosen[k]]

    draw = ImageDraw.Draw(image)
    size = max(12, image.size[0] // 90)
    for i, (box, c, conf) in enumerate(zip(xyxy, classes, confidences)):
        role = config.DETECTION_CLASSES[c]
        text = clubs.get(i, role)
        draw.rectangle([float(v) for v in box], outline = ROLE_COLORS[role], width = max(2, size // 6))
        label(draw, (float(box[0]), float(box[1])), text, ROLE_COLORS[role], size)
        rows.append({'image': name, 'type': 'frame', 'role': role, 'detection_confidence': round(float(conf), 3),
                     'club': clubs.get(i, ''), 'club_probability': round(float(club_conf[i]), 3) if i in club_conf else '',
                     'x1': round(float(box[0]), 1), 'y1': round(float(box[1]), 1), 'x2': round(float(box[2]), 1), 'y2': round(float(box[3]), 1)})
    counts = pd.Series([config.DETECTION_CLASSES[c] for c in classes]).value_counts().to_dict()
    return image, "{} players, {} goalkeepers, {} referees, {} balls".format(
        counts.get('player', 0), counts.get('goalkeeper', 0), counts.get('referee', 0), counts.get('ball', 0))


def run_on_crop(image, name, club_model, match_clubs, device, rows):
    probabilities = utils.club_probabilities(club_model, image, [(0, 0, image.size[0], image.size[1])], device)[0]
    if match_clubs is not None:
        order = sorted(match_clubs, key = lambda i: -probabilities[i])
    else:
        order = list(np.argsort(-probabilities)[:3])
    top = [(config.CLUB_NAMES[i], float(probabilities[i])) for i in order]
    for rank, (club, p) in enumerate(top, 1):
        rows.append({'image': name, 'type': 'crop', 'role': 'player', 'rank': rank, 'club': club, 'club_probability': round(p, 3)})

    shown = image.resize((image.size[0] * 300 // image.size[1], 300)) if image.size[1] < 300 else image.copy()
    canvas = Image.new('RGB', (shown.size[0] + 260, shown.size[1]), (255, 255, 255))
    canvas.paste(shown, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for k, (club, p) in enumerate(top):
        draw.text((shown.size[0] + 10, 10 + 30 * k), "{}. {}  {:.0f} %".format(k + 1, club, 100 * p), fill = (0, 0, 0), font = font(18))
    return canvas, "{} ({:.0f} %)".format(top[0][0], 100 * top[0][1])


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default = os.path.join(ROOT, 'demo', 'samples'), help = 'an image or a folder of images')
    parser.add_argument('--output', default = os.path.join(config.RESULTS_DIR, 'demo'), help = 'folder for the results')
    parser.add_argument('--clubs', default = None, help = 'optional: the two clubs playing, e.g. "Real Madrid,Malaga"')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    download_checkpoints()
    club_model = load_club_classifier(config.CLASSIFIER_CHECKPOINT, len(config.CLUB_NAMES), device)
    detector = load_detector(config.DETECTOR_CHECKPOINT)

    match_clubs = None
    if args.clubs:
        names = [c.strip() for c in args.clubs.split(',')]
        unknown = [c for c in names if c not in config.CLUB_NAMES]
        if len(names) != 2 or unknown:
            sys.exit("--clubs needs two of: " + ", ".join(config.CLUB_NAMES))
        match_clubs = [config.CLUB_NAMES.index(c) for c in names]

    if os.path.isdir(args.input):
        files = sorted(os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(IMAGE_TYPES))
    else:
        files = [args.input]
    if not files:
        sys.exit("No images found in " + args.input + " (see demo/samples/README.md)")

    os.makedirs(args.output, exist_ok = True)
    rows = []
    for path in files:
        name = os.path.basename(path)
        image = Image.open(path).convert('RGB')
        if image.size[1] > image.size[0]:          # taller than wide: one player
            annotated, summary = run_on_crop(image, name, club_model, match_clubs, device, rows)
        else:                                       # full frame
            annotated, summary = run_on_frame(image, name, detector, club_model, match_clubs, device, rows)
        out = os.path.join(args.output, os.path.splitext(name)[0] + '_result.jpg')
        annotated.save(out, quality = 92)
        print("{:40s} -> {}".format(name, summary))

    pd.DataFrame(rows).to_csv(os.path.join(args.output, 'predictions.csv'), index = False)
    print("\nSaved", len(files), "annotated images and predictions.csv to", args.output)


if __name__ == '__main__':
    main()
