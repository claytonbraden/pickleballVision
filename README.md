### Pickleball Vision

## Overview

Pickleball Vision is a computer vision project focused on automatically detecting, tracking, and analyzing pickleball movement from match footage. Using supervised learning and fine-tuned YOLO object detection models, the system identifies the pickleball across video frames, extracts its X/Y coordinates, and reconstructs its trajectory within a simulated pickleball court environment.

The project also explores trajectory-based event detection to identify paddle-to-ball contact (hits), providing a foundation for automated match analysis and performance insights.

## Project Objectives

- **Object Detection:** Fine-tune YOLO models using manually annotated pickleball match footage to detect the ball across individual video frames.
- **Ball Tracking:** Extract and associate ball detections across consecutive frames to reconstruct ball movement and trajectories.
- **Trajectory Visualization:** Map detected ball coordinates onto simulated pickleball court environments using X/Y coordinate transformations.
- **Hit Detection:** Analyze changes in ball position, velocity, and trajectory to identify potential paddle-to-ball contact events.
- **Model Evaluation:** Evaluate detection performance using precision, recall, mAP, and false-positive analysis, including frames where the ball is not visible.
- **Court Mapping:** Calibrate pickleball court settings to various camera view frames, implement and calibrate to reference frames
- **Ball Plotting:** Using X/Y pixel positions of the tracked ball from fine tuned model and court mapping reference frames, transform into a developed 2D arial view court to plot X/Y positions of the ball.
- **Hit Counter:** Using output from ball plotting, detect patterns in X/Y position to detect a hit and number of hits within a given rally/

## Limitations
    - Due to github size limits, .pt files, video (.mp4), and frames (.png/.jpg) are not uploaded (this means some folders will be empty)
    - YOLOv8x.pt used as main baseline model -->'
    - Training video links - Download using /video_manipulation_scripts/youtubeVideoDownloader.py - (video name: YT video link):
        - Johns-Tardio: https://www.youtube.com/watch?v=Vzny7HAc7cA
        - Sock-Hovenir: https://www.youtube.com/watch?v=LeZy5JSL_uY
        - Waters-Bright: https://www.youtube.com/watch?v=tneBskVlkAM
        - Johns-Tardio_testSet: https://www.youtube.com/watch?v=fU4NKDhOeWo


## Technologies

- Python
- PyTorch
- Ultralytics YOLO (YOLOv8 / YOLO26)
- OpenCV
- NumPy
- Matplotlib
- Supervised Machine Learning
- Object Detection & Computer Vision

## Development Pipeline

1. **Video Collection Processing:** Download various matches. Split match footage into individual clips and extract frames at specified intervals.
    - /video_maninipulation_scripts/youtubeVideoDownloader.py --> downloads youtube videos 
        -- Videos for this project found in directory /statoc
    - /video_maninipulation_scripts/videoTimeStampApp.py --> helpful app to filter out in-play times and out of play times.
    - /video_maninipulation_scripts/videoToFrames.py --> splits videos into intervals
2. **Data Annotation:** Manually annotate pickleball bounding boxes and identify frames where the ball is not visible. 
Data converted into yolo specified format. Need training set, validation set, and test set
    - labelBall.py --> Labeling tool of bounding box around pickleball, sends output info (X, Y, Box size, or no ball visible) to specified folder.
    - Labels for this project found in /labels, output is in CSV format
    - make_dataset.py --> Makes the training and val. sets. 
    Converts CSV data of pickleball bounding boxes into YOLOv8-ready dataset.
        - Sets found in /yolo_data_and_models/yolo_dataset
        - 80/20 Training/Validation split
        - Use frames from several videos to get variation on court color, lighting, different camera angles.
        - incorporates negative frames into data set found in /negative_frames on model v1.2
    -- make_testset.py --> 
        - Sets found in /yolo_data_and_models/yolo_dataset
        - Use frames from unseen video(s) not used in make_dataset.py --> used frames from frames_out/frames_out_Johns-Tardio_testSet
3. **Model Training:** Fine-tune pretrained YOLO models using yolo formatted dataset.
    - Downloaded models found in /yolo_data_and_models/yolo_models
    - Frames (with no labels) provided to models using yolo classified "ball" as the detection object. 
        - Baseline results found in /yolo_data_and_models/yolo_baseline_out
    - train.py --> uses Ultralytics built in model training function
    - Updated model found /runs
4. **Evaluation:** Run inference on match footage to identify ball locations and confidence scores.
    - evalYOLO.py
    - compareModels.py
    - sideBySideCompare.py
5. **Court Mapping:** Create simulated court by mapping various frames to court positions --> /ballPlotting
    - courtMap.py --> Selects court land marks on various frames
    - calibrateCourt.py --> Calculates the trasformation of pixel coordinates from courtMap.py
6. **Ball Tracking and Plotting:** Associate detections across frames to generate continuous ball trajectories. --> /ballPlotting
    - plotBall.py + viewRegistrar --> Recognizes which calibrated camera view matches each video frame
        - Maps the detected ball position onto the standardized court.
7. **Hit Detection:** Analyze trajectory discontinuities and changes in ball velocity to identify potential hit events. --> /hitCounter
    - countHits.py --> checks the changes from the CSV map generated by plotBall.py. Checks for changes likely to indicate a hit.
    - scoreHits.py --> goes throughout the frames to see where countHits.py fires. Scores the hits throughout a rally
8. **Put it all together with a video:** 
    - /ballPlotting/runAllClips.py --> script used for specific clips to run them all through steps 5-7 
    - /ballPlotting/makeFinalVideo --> script used to show side by side video with ball plotting, and hit detections
    
