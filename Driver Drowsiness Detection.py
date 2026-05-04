#!/usr/bin/env python
from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
import argparse
import imutils
import time
import dlib
import math
import cv2
import numpy as np
import winsound
from EAR import eye_aspect_ratio
from MAR import mouth_aspect_ratio
from HeadPose import getHeadTiltAndCoords

# UI Color Scheme
COLOR_NORMAL = (0, 255, 0)      # Green
COLOR_WARNING = (0, 165, 255)   # Orange
COLOR_ALERT = (0, 0, 255)       # Red
COLOR_BG = (30, 30, 30)         # Dark gray background
COLOR_TEXT = (255, 255, 255)    # White text

def draw_dashboard(frame, ear, mar, head_tilt, eye_status, mouth_status, phone_status, fps):
    """Draw professional dashboard panel on the frame"""
    h, w = frame.shape[:2]
    panel_width = 300
    panel_x = w - panel_width

    # Draw semi-transparent panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, 0), (w, h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)

    # Draw panel border
    cv2.rectangle(frame, (panel_x, 0), (w, h), COLOR_TEXT, 2)

    y_offset = 30
    line_height = 30

    # Title
    cv2.putText(frame, "VEHICLE DASHBOARD", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT, 2)
    y_offset += line_height + 5

    # Separator line
    cv2.line(frame, (panel_x + 10, y_offset), (w - 10, y_offset), COLOR_TEXT, 1)
    y_offset += 20

    # Overall status indicator
    overall_color = COLOR_NORMAL
    if eye_status == "ALERT" or mouth_status == "ALERT" or phone_status == "ALERT":
        overall_color = COLOR_ALERT
        overall_text = "⚠ DANGER"
    elif eye_status == "WARNING" or mouth_status == "WARNING" or phone_status == "WARNING":
        overall_color = COLOR_WARNING
        overall_text = "⚡ ATTENTION"
    else:
        overall_text = "✓ SAFE"

    cv2.rectangle(frame, (panel_x + 10, y_offset), (w - 10, y_offset + 30), overall_color, -1)
    cv2.putText(frame, overall_text, (panel_x + 25, y_offset + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    y_offset += 45

    # Eye Status
    cv2.putText(frame, "EYE", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    cv2.putText(frame, f"{eye_status}", (panel_x + 110, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ALERT if eye_status == "ALERT" else COLOR_WARNING if eye_status == "WARNING" else COLOR_NORMAL, 1)
    y_offset += 25
    cv2.putText(frame, f"EAR: {ear:.3f}", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
    y_offset += 20

    bar_width = 220
    bar_height = 12
    bar_x = panel_x + 15
    bar_y = y_offset
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), COLOR_TEXT, 1)
    ear_ratio = min(max((ear - 0.15) / 0.35, 0.0), 1.0)
    filled_width = int(bar_width * ear_ratio)
    bar_color = COLOR_NORMAL if ear_ratio > 0.6 else COLOR_WARNING if ear_ratio > 0.35 else COLOR_ALERT
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), bar_color, -1)
    y_offset += 30

    # Mouth Status
    cv2.putText(frame, "MOUTH", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    cv2.putText(frame, f"{mouth_status}", (panel_x + 110, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ALERT if mouth_status == "ALERT" else COLOR_WARNING if mouth_status == "WARNING" else COLOR_NORMAL, 1)
    y_offset += 25
    cv2.putText(frame, f"MAR: {mar:.3f}", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
    y_offset += 20

    cv2.rectangle(frame, (bar_x, y_offset), (bar_x + bar_width, y_offset + bar_height), COLOR_TEXT, 1)
    mar_ratio = min(max((mar - 0.3) / 0.7, 0.0), 1.0)
    filled_width = int(bar_width * mar_ratio)
    bar_color = COLOR_ALERT if mar_ratio > 0.7 else COLOR_WARNING if mar_ratio > 0.5 else COLOR_NORMAL
    cv2.rectangle(frame, (bar_x, y_offset), (bar_x + filled_width, y_offset + bar_height), bar_color, -1)
    y_offset += 30

    # Phone Distraction Status
    cv2.putText(frame, "DISTRACTIONS", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    y_offset += 24
    cv2.putText(frame, f"PHONE: {phone_status}", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_ALERT if phone_status == "ALERT" else COLOR_WARNING if phone_status == "WARNING" else COLOR_NORMAL, 1)
    y_offset += 25

    # Head Orientation
    cv2.putText(frame, "HEAD ORIENTATION", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    y_offset += 20
    if head_tilt is not None:
        cv2.putText(frame, f"Pitch: {head_tilt[0]:.1f}°", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
        y_offset += 18
        cv2.putText(frame, f"Yaw: {head_tilt[1]:.1f}°", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
        y_offset += 18
        cv2.putText(frame, f"Roll: {head_tilt[2]:.1f}°", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
    else:
        cv2.putText(frame, "Pitch: N/A", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
        y_offset += 18
        cv2.putText(frame, "Yaw: N/A", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
        y_offset += 18
        cv2.putText(frame, "Roll: N/A", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1)
    y_offset += 20

    # Separator line
    cv2.line(frame, (panel_x + 10, y_offset), (w - 10, y_offset), COLOR_TEXT, 1)
    y_offset += 20

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_NORMAL, 1)

# initialize dlib's face detector (HOG-based) and then create the
# facial landmark predictor
print("[INFO] loading facial landmark predictor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(
    './dlib_shape_predictor/shape_predictor_68_face_landmarks.dat')

# initialize the video stream and sleep for a bit, allowing the
# camera sensor to warm up
print("[INFO] initializing camera...")

vs = VideoStream(src=0).start()
# vs = VideoStream(usePiCamera=True).start() # Raspberry Pi
time.sleep(2.0)

# 400x225 to 1024x576
frame_width = 1024
frame_height = 576

# loop over the frames from the video stream
# 2D image points. If you change the image, you need to change vector
image_points = np.array([
    (359, 391),     # Nose tip 34
    (399, 561),     # Chin 9
    (337, 297),     # Left eye left corner 37
    (513, 301),     # Right eye right corne 46
    (345, 465),     # Left Mouth corner 49
    (453, 469)      # Right mouth corner 55
], dtype="double")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

EYE_AR_THRESH = 0.25
MOUTH_AR_THRESH = 0.79
EYE_AR_CONSEC_FRAMES = 3
COUNTER = 0

# Audio alert variables and timing
ALERT_COOLDOWN = 2.0  # Cooldown time (seconds) between alerts
DROWSINESS_DURATION_THRESHOLD = 1.0  # Require 1 second of closed eyes/open mouth before alert
PHONE_ALERT_PITCH = 18.0  # phone distraction pitch threshold
PHONE_ALERT_YAW = 20.0    # phone distraction yaw threshold
last_eye_alert_time = 0
last_mouth_alert_time = 0
last_phone_alert_time = 0
eyes_closed_start_time = None  # Timestamp when eyes first detected as closed
mouth_open_start_time = None  # Timestamp when mouth first detected as open
phone_distract_start_time = None  # Timestamp when phone distraction first detected

# grab the indexes of the facial landmarks for the mouth
(mStart, mEnd) = (49, 68)

# FPS calculation
fps_start_time = time.time()
fps_frame_count = 0
fps = 0

while True:
    # grab the frame from the threaded video stream, resize it to
    # have a maximum width of 400 pixels, and convert it to
    # grayscale
    frame = vs.read()
    if frame is None:
        continue
    frame = imutils.resize(frame, width=1024, height=576)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = gray.shape
    
    # FPS calculation
    fps_frame_count += 1
    elapsed = time.time() - fps_start_time
    if elapsed >= 1.0:
        fps = fps_frame_count / elapsed
        fps_frame_count = 0
        fps_start_time = time.time()

    # detect faces in the grayscale frame
    rects = detector(gray, 0)
    
    # Initialize status variables
    eye_status = "NORMAL"
    mouth_status = "NORMAL"
    phone_status = "NORMAL"
    current_ear = 0
    current_mar = 0
    current_head_tilt = None

    # Find the closest face if multiple faces detected
    if len(rects) > 0:
        closest_rect = max(rects, key=lambda rect: rect.width() * rect.height())
        rects = [closest_rect]  # Only process the closest face

    # loop over the face detections
    for rect in rects:
        # compute the bounding box of the face and draw it on the
        # frame
        (bX, bY, bW, bH) = face_utils.rect_to_bb(rect)
        cv2.rectangle(frame, (bX, bY), (bX + bW, bY + bH), COLOR_NORMAL, 2)
        # determine the facial landmarks for the face region, then
        # convert the facial landmark (x, y)-coordinates to a NumPy
        # array
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # extract the left and right eye coordinates, then use the
        # coordinates to compute the eye aspect ratio for both eyes
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        # average the eye aspect ratio together for both eyes
        ear = (leftEAR + rightEAR) / 2.0
        current_ear = ear

        # no eye contour lines on the dashboard UI; only face rectangle is shown

        # check to see if the eye aspect ratio is below the blink
        # threshold, and if so, increment the blink frame counter
        if ear < EYE_AR_THRESH:
            COUNTER += 1
            # if the eyes were closed for a sufficient number of times
            # then show the warning
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                eye_status = "CLOSED"
                
                # Track when eyes first started closing
                if eyes_closed_start_time is None:
                    eyes_closed_start_time = time.time()
                
                # Only trigger alert if eyes have been closed for 1+ second
                current_time = time.time()
                if current_time - eyes_closed_start_time >= DROWSINESS_DURATION_THRESHOLD:
                    eye_status = "ALERT"
                    if current_time - last_eye_alert_time >= ALERT_COOLDOWN:
                        winsound.Beep(1000, 1500)  # 1000 Hz, 1500ms duration (1.5 seconds)
                        last_eye_alert_time = current_time
            # otherwise, the eye aspect ratio is not below the blink
            # threshold, so reset the counter and alarm
        else:
            COUNTER = 0
            eye_status = "NORMAL"
            eyes_closed_start_time = None  # Reset timer when eyes open

        mouth = shape[mStart:mEnd]

        mouthMAR = mouth_aspect_ratio(mouth)
        mar = mouthMAR
        current_mar = mar
        # no mouth contour lines on the dashboard UI; only face rectangle is shown

        # Draw text if mouth is open
        if mar > MOUTH_AR_THRESH:
            mouth_status = "OPEN"
            
            # Track when mouth first opened
            if mouth_open_start_time is None:
                mouth_open_start_time = time.time()
            
            # Only trigger alert if mouth has been open for 1+ second
            current_time = time.time()
            if current_time - mouth_open_start_time >= DROWSINESS_DURATION_THRESHOLD:
                mouth_status = "ALERT"
                if current_time - last_mouth_alert_time >= ALERT_COOLDOWN:
                    winsound.Beep(800, 1500)  # 800 Hz, 1500ms duration (1.5 seconds)
                    last_mouth_alert_time = current_time
        else:
            mouth_status = "NORMAL"
            mouth_open_start_time = None  # Reset timer when mouth closes

        # loop over the (x, y)-coordinates for the facial landmarks
        # and update only the key reference points used for head pose
        for (i, (x, y)) in enumerate(shape):
            if i == 33:  # Nose tip
                image_points[0] = np.array([x, y], dtype='double')
            elif i == 8:  # Chin
                image_points[1] = np.array([x, y], dtype='double')
            elif i == 36:  # Left eye left corner
                image_points[2] = np.array([x, y], dtype='double')
            elif i == 45:  # Right eye right corner
                image_points[3] = np.array([x, y], dtype='double')
            elif i == 48:  # Left mouth corner
                image_points[4] = np.array([x, y], dtype='double')
            elif i == 54:  # Right mouth corner
                image_points[5] = np.array([x, y], dtype='double')

        (head_tilt_degree, start_point, end_point,
            end_point_alt) = getHeadTiltAndCoords(size, image_points, frame_height)
        current_head_tilt = head_tilt_degree

        # Detect phone distraction only when head pose strongly matches phone use
        if current_head_tilt is not None:
            pitch, yaw, roll = current_head_tilt
            current_time = time.time()
            looking_down = pitch > PHONE_ALERT_PITCH
            looking_side = abs(yaw) > PHONE_ALERT_YAW
            phone_warning = looking_down and looking_side
            if phone_warning:
                if phone_distract_start_time is None:
                    phone_distract_start_time = current_time
                    phone_status = "WARNING"
                elif current_time - phone_distract_start_time >= DROWSINESS_DURATION_THRESHOLD:
                    phone_status = "ALERT"
                    if current_time - last_phone_alert_time >= ALERT_COOLDOWN and eye_status == "NORMAL" and mouth_status == "NORMAL":
                        winsound.Beep(1200, 1500)  # 1200 Hz, 1500ms duration
                        last_phone_alert_time = current_time
                else:
                    phone_status = "WARNING"
            else:
                phone_status = "NORMAL"
                phone_distract_start_time = None

    # Draw professional dashboard panel
    draw_dashboard(frame, current_ear, current_mar, current_head_tilt, eye_status, mouth_status, phone_status, fps)
    
    # show the frame
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    # if the `q` key was pressed, break from the loop
    if key == ord("q"):
        break

# print(image_points)

# do a bit of cleanup
cv2.destroyAllWindows()
vs.stop()
