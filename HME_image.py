import cv2
import mediapipe as mp

# Initialising MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Load image
image_path = 'stand.jpg'
image = cv2.imread(image_path)
if image is None:
    raise SystemExit("Could not read 'stand.jpg'. Run the script from the repo folder.")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Perform pose estimation
results = pose.process(image_rgb)

# Draw landmarks only (no connecting lines) and save the result
annotated_image = image.copy()
if results.pose_landmarks:
    print("Pose landmarks detected")

    # Extract landmark data
    for idx, landmark in enumerate(results.pose_landmarks.landmark):
        print(f"Landmark {idx}: (x: {landmark.x}, y: {landmark.y}, z: {landmark.z})")

    mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks)
    cv2.imwrite("HME-output.png", annotated_image)
    print("Annotated image saved as HME-output.png")
else:
    print("No pose landmarks detected")

# Display output image (press any key to close)
cv2.imshow("Pose Landmarks", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Release resources
pose.close()
