import cv2
import torch
from ultralytics import YOLO
import numpy as np
from collections import deque

def estimate_camera_motion(prev_gray, frame_gray):
    # Use feature-based method to estimate camera motion
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

    # Detect good features to track
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, **feature_params)

    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, frame_gray, p0, None, **lk_params)

    # Select good points
    good_new = p1[st == 1]
    good_old = p0[st == 1]

    # Estimate affine transformation (translation, rotation, scaling)
    if len(good_old) >= 4 and len(good_new) >= 4:
        M, _ = cv2.estimateAffinePartial2D(good_old, good_new)
        if M is not None:
            dx = M[0, 2]  # Translation in x
            dy = M[1, 2]  # Translation in y
        else:
            dx = 0
            dy = 0
    else:
        dx = 0
        dy = 0

    return dx, dy

# Load YOLOv5 model
model_path = 'last.pt'  # Replace with your model path
model = YOLO(model_path)

# Open video file
video_path = 'testvideo.mp4'  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Set the desired width and height for the output frames
output_width = 640
output_height = 480
margin = 70  # Define the margin to ignore detections near the edges
min_bbox_size = 30  # Minimum width/height of the bounding box
tracking_distance_threshold = 70  # Threshold for tracking distance

# Initialize previous frames and object positions
prev_positions = {}
object_id_counter = 0  # Counter to assign unique IDs to objects
frame_count = 0  # Initialize frame count

# Set confidence threshold
confidence_threshold = 0.4  # Adjust this value higher to reduce false positives

# Create a mask image for drawing purposes
mask = None

# Initialize previous frame
prev_gray = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize the frame
    frame = cv2.resize(frame, (output_width, output_height))

    # Apply Gaussian blur to reduce noise
    frame_blurred = cv2.GaussianBlur(frame, (5, 5), 0)

    # Convert frame to grayscale for feature tracking
    frame_gray = cv2.cvtColor(frame_blurred, cv2.COLOR_BGR2GRAY)

    # Estimate camera motion if previous frame is available
    if prev_gray is not None:
        dx, dy = estimate_camera_motion(prev_gray, frame_gray)
    else:
        dx, dy = 0, 0

    # Perform object detection
    results = model(frame_blurred)

    # Initialize mask if it is None
    if mask is None:
        mask = np.zeros_like(frame)

    current_positions = []

    # Draw bounding boxes and labels on the frame
    for result in results:
        boxes = result.boxes  # Bounding boxes in the result
        for box in boxes:
            # Extract bounding box coordinates, confidence score, and class
            xmin, ymin, xmax, ymax = box.xyxy[0].cpu().numpy()
            conf = box.conf.cpu().numpy().item()  # Extract the scalar value
            cls = int(box.cls.cpu().numpy().item())  # Extract the scalar value and convert to int

            # Only consider detections with confidence above the threshold
            if conf > confidence_threshold:
                label = f"{model.names[cls]} {conf:.2f}"
                
                # Define center of the bounding box to track
                center_x = int((xmin + xmax) / 2)
                center_y = int((ymin + ymax) / 2)
                bbox_width = int(xmax - xmin)
                bbox_height = int(ymax - ymin)

                # Ignore detections near the edges and small bounding boxes
                if bbox_width < min_bbox_size or bbox_height < min_bbox_size:
                    continue
                if center_x < margin or center_x > output_width - margin:
                    continue

                # Adjust center position by camera motion
                center_x -= int(dx)
                center_y -= int(dy)

                # Draw rectangle and label
                cv2.rectangle(frame, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
                cv2.putText(frame, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Check if the object has been previously detected
                detected = False
                for obj_id, positions in prev_positions.items():
                    if positions and np.linalg.norm(np.array([center_x, center_y]) - np.array(positions[-1][1])) < tracking_distance_threshold:
                        # Update existing object position
                        prev_positions[obj_id].append((frame_count, (center_x, center_y)))
                        current_positions.append((obj_id, center_x, center_y))
                        detected = True
                        break

                if not detected:
                    # Assign a new ID to the detected object
                    object_id_counter += 1
                    prev_positions[object_id_counter] = deque(maxlen=10)
                    prev_positions[object_id_counter].append((frame_count, (center_x, center_y)))
                    current_positions.append((object_id_counter, center_x, center_y))

    # Compare current positions with positions from 10 frames ago
    for obj_id, center_x, center_y in current_positions:
        positions = prev_positions[obj_id]
        if len(positions) == 10:
            old_frame_idx, old_pos = positions[0]
            old_center_x, old_center_y = old_pos

            # Determine direction based on positional change
            if center_x < old_center_x - 1:
                direction = "Left"
                if old_center_x - center_x >= 5:  # Significant left movement
                    cv2.putText(frame, direction, (center_x, center_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)
            elif center_x > old_center_x + 1:
                direction = "Right"
                if center_x - old_center_x >= 2:  # Significant right movement
                    cv2.putText(frame, direction, (center_x, center_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)

    # Display the frame
    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Update the previous frame
    prev_gray = frame_gray.copy()
    frame_count += 1  # Increment frame count

# Release resources
cap.release()
cv2.destroyAllWindows()
