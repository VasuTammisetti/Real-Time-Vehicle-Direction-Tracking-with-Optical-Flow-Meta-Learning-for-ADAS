import cv2
import torch
from ultralytics import YOLO
import numpy as np

# Load YOLOv5 model
model_path = 'last.pt'  # Replace with your model path
model = YOLO(model_path)

# Open video file
video_path = 'testvideo.mp4'  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Set the desired width and height for the output frames
output_width = 640
output_height = 480

# Parameters for Lucas-Kanade optical flow
lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Initialize tracking points and previous frame
tracking_points = None
old_gray = None

# Create a mask image for drawing purposes
mask = None
frame_count = 0  # To keep track of frames for periodic mask clearing

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize the frame
    frame = cv2.resize(frame, (output_width, output_height))

    # Apply Gaussian blur to reduce noise
    frame_blurred = cv2.GaussianBlur(frame, (5, 5), 0)

    # Convert frame to grayscale for optical flow
    frame_gray = cv2.cvtColor(frame_blurred, cv2.COLOR_BGR2GRAY)

    # Perform object detection
    results = model(frame_blurred)

    # Initialize mask and old_gray if they are None
    if mask is None:
        mask = np.zeros_like(frame)
    if old_gray is None:
        old_gray = frame_gray

    # Draw bounding boxes and labels on the frame
    for result in results:
        boxes = result.boxes  # Bounding boxes in the result
        for box in boxes:
            # Extract bounding box coordinates, confidence score, and class
            xmin, ymin, xmax, ymax = box.xyxy[0].cpu().numpy()
            conf = box.conf.cpu().numpy().item()  # Extract the scalar value
            cls = int(box.cls.cpu().numpy().item())  # Extract the scalar value and convert to int
            label = f"{model.names[cls]} {conf:.2f}"

            # Draw rectangle and label
            cv2.rectangle(frame, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
            cv2.putText(frame, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Define center of the bounding box to track
            center_x = int((xmin + xmax) / 2)
            center_y = int((ymin + ymax) / 2)
            tracking_point = np.array([[center_x, center_y]], dtype=np.float32).reshape(-1, 1, 2)

            # Initialize tracking points if they are None
            if tracking_points is None:
                tracking_points = tracking_point
            else:
                tracking_points = np.vstack((tracking_points, tracking_point))

    # Calculate optical flow if tracking points are available
    if tracking_points is not None and len(tracking_points) > 0:
        new_points, status, error = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, tracking_points, None, **lk_params)

        # Select the points that have been found
        good_new = new_points[status.flatten() == 1]
        good_old = tracking_points[status.flatten() == 1]

        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            a, b = int(a), int(b)
            c, d = int(c), int(d)
            mask = cv2.line(mask, (a, b), (c, d), (0, 255, 0), 2)
            frame = cv2.circle(frame, (a, b), 5, (0, 0, 255), -1)

            # Determine direction based on optical flow
            direction = "Left" if a < c else "Right"
            cv2.putText(frame, direction, (a, b - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 1, cv2.LINE_AA)

        # Update tracking points for the next iteration
        tracking_points = good_new.reshape(-1, 1, 2)

    # Overlay the optical flow on the frame
    frame = cv2.add(frame, mask)

    # Display the frame
    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Update the previous frame and previous points
    old_gray = frame_gray.copy()

    # Clear the mask periodically to avoid accumulation of blur lines
    frame_count += 1
    if frame_count % 30 == 0:  # Clear mask every 30 frames
        mask = np.zeros_like(frame)

# Release resources
cap.release()
cv2.destroyAllWindows()
