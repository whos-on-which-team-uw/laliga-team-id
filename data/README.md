# data/

Empty on purpose: the SoccerNet-v3 frames are broadcast images shared under the SoccerNet NDA, so they cannot be published here.

`python src/main.py --steps data` downloads and prepares everything into this folder:

| Path | Content |
|---|---|
| `soccernet_v3/spain_laliga/...` | `Labels-v3.json` (public) and `Frames-v3.zip` (NDA) of the 79 La Liga games |
| `yolo_data/` | the frames in YOLO format (images + box labels), split train / val / test |
| `laliga_crops.npy` | 64,658 player crops (96 x 48 x 3) |
| `laliga_crops.csv` | one row per crop: game, image, box, half, team side, automatic club label, split |

To get the frames: request access to the gated Hugging Face dataset
[SoccerNet/SoccerNet_raw_HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ) (SoccerNet NDA), create a READ token and log in with `hf auth login`.
