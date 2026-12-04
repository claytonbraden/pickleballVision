Goal: Plot x, y coordinates on simulated pickleball

A pixel-to-court mapping is only valid for one camera view, so each view you use needs its own calibration.

1. Calibrate once per distinct view. In calibrateCourt.py you click painted-line intersections (corners, kitchen lines, centerlines). It saves a reference frame and the mapping.

2. Match each frame to a saved view. plotBall.py matches every frame’s background features to your reference frames. That follows small pans and zooms and recognizes a view you return to after a cut. Frames that match no view are skipped and marked uncalibrated.

3. Map the ball. It takes the most confident ball box from your model per frame, maps it onto the court, removes one-frame false detections, and marks likely bounces.

python calibrateCourt.py --video ../static/Johns-Tardio.mp4