# demo/samples/

Sample inputs for `python demo/demo.py`. All six come from the SoccerNet-v3 **test** matches, which were never used for training or model selection. The true club is in each file name.

| File | Type | Source (test match) |
|---|---|---|
| `frame1_LasPalmas-RealMadrid.jpg` | full broadcast frame (wide view) | 2016-09-24 Las Palmas – Real Madrid |
| `frame2_RealMadrid-AtlMadrid.jpg` | full broadcast frame (wide view) | 2016-02-27 Real Madrid – Atl. Madrid |
| `frame3_RealMadrid-Betis_closeup.jpg` | full broadcast frame (close-up) | 2017-03-12 Real Madrid – Betis |
| `player1_AtlMadrid.jpg` | single player crop | 2016-02-27 Real Madrid – Atl. Madrid |
| `player2_Valencia.jpg` | single player crop | 2016-05-08 Real Madrid – Valencia |
| `player3_LasPalmas.jpg` | single player crop | 2016-09-24 Las Palmas – Real Madrid |

How the demo treats an image:

* **full broadcast frames** (wider than tall): YOLO detects everyone and each player gets a club name
* **single player crops** (taller than wide): the club classifier gives its top-3 clubs

You can add your own `.jpg` / `.png` images here, for example a screenshot of a La Liga match.

*Images: SoccerNet-v3 frames (La Liga broadcasts), included as research examples; see Acknowledgments in the main README.*
