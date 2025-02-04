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

# Initialize previous frame and previous points
prev_points = None
prev_gray = None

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

    # Initialize mask if it is None
    if mask is None:
        mask = np.zeros_like(frame)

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
            current_points = np.array([[center_x, center_y]], dtype=np.float32)

            if prev_points is not None and prev_gray is not None:
                # Calculate dense optical flow
                if prev_gray.shape == frame_gray.shape:
                    flow = cv2.calcOpticalFlowFarneback(prev_gray, frame_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

                    # Calculate motion vectors and angle
                    for i, (new, old) in enumerate(zip(current_points, prev_points)):
                        dx = flow[int(old[1]), int(old[0]), 0]
                        dy = flow[int(old[1]), int(old[0]), 1]
                        angle = np.arctan2(dy, dx) * 180 / np.pi

                        # Determine direction based on angle
                        if angle > 15:
                            direction = "Right"
                        elif angle < -15:
                            direction = "Left"
                        else:
                            direction = "Straight"

                        cv2.putText(frame, direction, (center_x, center_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)

            # Update tracking points for the next iteration
            prev_points = current_points

    # Overlay the optical flow on the frame
    frame = cv2.add(frame, mask)

    # Display the frame
    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Update the previous frame and previous points
    prev_gray = frame_gray.copy()

    # Clear the mask periodically to avoid accumulation of blur lines
    frame_count += 1
    if frame_count % 30 == 0:  # Clear mask every 30 frames
        mask = np.zeros_like(frame)

# Release resources
cap.release()
cv2.destroyAllWindows()
