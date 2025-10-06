import cv2
import mediapipe as mp

#the setup for the mediapipe 
mp_hands = mp.solutions.hands 
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

#Detections 
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


#Monkey images 
monkey_thinking = cv2.imread("monkey_thinking.jpeg")
monkey_idea = cv2.imread("monkey_idea.jpeg")

#The resizing of the monkey images
monkey_thinking = cv2.resize(monkey_thinking, (200, 200))
monkey_idea = cv2.resize(monkey_idea, (200, 200))

#The webcame opening 
cap = cv2.VideoCapture(0)

#The pose detection setup 
with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands, \
     mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.7) as face_mesh:
    
    current_image = monkey_thinking #it starts with the monkey thinking 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            print("Camera not detected")
            break 

        frame = cv2.flip(frame, 1) #mirror the image 
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        #Processing the detections 
        hand_results = hands.process(rgb_frame)
        face_results = face_mesh.process(rgb_frame) 
        
        #The blue box for face 
        if face_results.multi_face_landmarks:
            h, w, _ = frame.shape 
            for face_landmarks in face_results.multi_face_landmarks: 
                xs = [int(landmark.x * w) for landmark in face_landmarks.landmark]
                ys = [int(landmark.y * h) for landmark in face_landmarks.landmark]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
        
        #Hand marks and detection of gesture
        if hand_results.multi_hand_landmarks: 
            for hand_landmarks in hand_results.multi_hand_landmarks: 
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(144, 238, 144), thickness=2, circle_radius=2)
                )
                
                #Palm landmark for the gesture to even work 
                palm = hand_landmarks.landmark[0]
                if palm.y < 0.4: #hand higher on the screen for 'idea monkey'
                    current_image = monkey_idea
                else:
                    current_image = monkey_thinking 

        #Showing both windows 
        cv2.imshow("monkey mimic - camera", frame)
        cv2.imshow("monkey reaction - Image", current_image)

        if cv2.waitKey(5) & 0xFF == 27: #Press esc to exit 
            break

    cap.release()
    cv2.destroyALLWindows() 
                