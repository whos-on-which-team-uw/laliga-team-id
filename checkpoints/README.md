# checkpoints/

The trained models are not stored in git (they are downloaded automatically by `demo/demo.py`):

| File | Model | Download |
|---|---|---|
| `club_classifier.pt` | ResNet-18 club classifier (18 La Liga clubs), PyTorch `state_dict` | [Google Drive](https://drive.google.com/file/d/1Ncel4WSPDct73c2mZ8bDUiUuALU0H1TX/view?usp=sharing) |
| `yolo_best.pt` | YOLOv8n fine-tuned for player / goalkeeper / referee / ball (Ultralytics) | [Google Drive](https://drive.google.com/file/d/1GOXW8Zt-OvzItpk1yycz_3ECT-sQNB1V/view?usp=sharing) |

Load them in Python:

```python
from model import load_club_classifier, load_detector        # src/model.py
club_model = load_club_classifier('checkpoints/club_classifier.pt', num_classes = 18, device = 'cpu')
detector = load_detector('checkpoints/yolo_best.pt')
```
