import streamlit as st
import cv2
import mediapipe as mp

# ตั้งค่า MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
# เพิ่มโมเดลตรวจจับว่าเป็นมือข้างไหน (Multi-Hand)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

st.title("Finger Counter🖐️")
run = st.checkbox('เปิดกล้อง')
FRAME_WINDOW = st.image([])

#ตัวแปรกล้อง
camera = cv2.VideoCapture(0)

while run:
    success, frame = camera.read()
    if not success:
        st.error("ไม่สามารถเข้าถึงกล้องได้")
        break

    frame = cv2.flip(frame, 1) 
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    total_fingers = 0

    if results.multi_hand_landmarks:
        # results.multi_handedness จะบอกว่าเป็นมือ Left หรือ Right
        for hand_index, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            finger_tips = [8, 12, 16, 20]
            fingers = []
            # เช็ค label ว่าเป็นมือซ้ายหรือขวา
            hand_label = results.multi_handedness[hand_index].classification[0].label
            
            if hand_label == "Right": # สำหรับมือขวา
                if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else: # สำหรับมือซ้าย 
                if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)
            for tip in finger_tips:
                if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
            
            total_fingers += fingers.count(1)
    cv2.putText(frame, f'Fingers: {total_fingers}', (50, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

camera.release()
cv2.destroyAllWindows()