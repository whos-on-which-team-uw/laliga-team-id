# notebooks/

`Final_Project_GusAlghamdi_KarryCheng.ipynb` is the full project report, run on Google Colab (T4 GPU), in the course lab format
(Prepare Data → Define Model → Define Hyperparameters → Identify Tracked Values → Train Model → Visualize & Evaluate, then questions Q1–Q5):

* data preparation and automatic club labels
* the four club classifiers: MLP on jersey colors, our CNN, our CNN tuned with Optuna, ResNet-18 transfer learning
* YOLOv8 detection of players, goalkeepers, referees and the ball
* the full pipeline with vs. without YOLO, and with the two known match clubs
* our answers to the analysis questions

All outputs are kept (example frames were saved as JPEG to keep the file small). The same code is organized as a program in `src/`.
