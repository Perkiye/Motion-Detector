import cv2
import mediapipe as mp

#The solutions 
mp_face_detection = mp.solutions.face_detection
mp_hands = mp.solutions.hands

#What opens the webcame 
cap = cv2.VideoCapture(0)

with mp_face_detection.FaceDetection(min_detection_confidence=0.7) as face_detection, \
     mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Convert the image to RGB (MediaPipe needs RGB)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_face = face_detection.process(image)
        results_hands = hands.process(image)

        # Convert back to BGR for OpenCV display
        frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        #Face Detection
        if results_face.detections:
            for detection in results_face.detections:
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x_min = int(bboxC.xmin * w)
                y_min = int(bboxC.ymin * h)
                box_w = int(bboxC.width * w)
                box_h = int(bboxC.height * h)

                # Draw blue rectangle around face
                cv2.rectangle(frame, (x_min, y_min), (x_min + box_w, y_min + box_h), (255, 0, 0), 2)

        #Hand Detection
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                # Draw landmarks
                for lm in hand_landmarks.landmark:
                    h, w, _ = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h) 
                    cv2.circle(frame, (cx, cy), 4, (144, 238, 144), -1) #The light green 

                    #connections between landmarks/hands
                    for connection in mp_hands.HAND_CONNECTIONS:
                        start_idx = connection[0]
                        end_idx = connection[1]
                        start = hand_landmarks.landmark[start_idx]
                        end = hand_landmarks.landmark[end_idx]
                        x1, y1 = int(start.x * w), int(start.y * h)
                        x2, y2 = int(end.x * w), int(end.y * h)
                        cv2.line(frame, (x1, y1), (x2, y2), (144, 238, 144), 2)
                

        #Camera Display
        cv2.imshow('Monkey Mimic', frame)

        if cv2.waitKey(5) & 0xFF == 27:  # Press ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
