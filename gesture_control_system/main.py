import cv2
import pyautogui
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time
import sys

pyautogui.FAILSAFE = False

# Screen size
screen_w, screen_h = pyautogui.size()

# Settings
SENSITIVITY = 5.5
CLICK_COOLDOWN = 0.15
PINCH_THRESHOLD = 0.065
VOLUME_PINCH_THRESHOLD = 0.045

# Tracking
last_rx, last_ry = None, None
cursor_x, cursor_y = screen_w // 2, screen_h // 2
last_click_time = 0
was_left_pinching = False
was_right_pinching = False
last_volume_time = 0
volume_pinch_start_y = None
exit_triggered = False

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Load model
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

def is_right_hand(landmarks):
    index_base = landmarks[5]
    thumb_tip = landmarks[4]
    return thumb_tip.x < index_base.x

def is_thumbs_up(landmarks):
    thumb_tip = landmarks[4]
    thumb_base = landmarks[3]
    thumb_up = thumb_tip.y < thumb_base.y
    fingers_down = all(landmarks[i].y > landmarks[i-2].y for i in [8, 12, 16, 20])
    return thumb_up and fingers_down

def get_hand_center(landmarks):
    wrist = landmarks[0]
    middle_base = landmarks[9]
    return (wrist.x + middle_base.x) / 2, (wrist.y + middle_base.y) / 2

def get_pinch_distance(landmarks):
    thumb = landmarks[4]
    index = landmarks[8]
    return math.sqrt((thumb.x - index.x)**2 + (thumb.y - index.y)**2)

def draw_hand(img, landmarks, h, w, color):
    connections = [(4, 8), (8, 12), (12, 16), (16, 20),
                   (0, 1), (1, 2), (2, 3), (3, 4),
                   (0, 5), (5, 6), (6, 7), (7, 8),
                   (0, 9), (9, 10), (10, 11), (11, 12),
                   (0, 13), (13, 14), (14, 15), (15, 16),
                   (0, 17), (17, 18), (18, 19), (19, 20)]
    
    for connection in connections:
        start = landmarks[connection[0]]
        end = landmarks[connection[1]]
        cv2.line(img, (int(start.x * w), int(start.y * h)), 
                 (int(end.x * w), int(end.y * h)), color, 2)
    
    for lm in landmarks:
        cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 3, color, -1)

print("=" * 50)
print("GESTURE CONTROL")
print("=" * 50)
print("")
print("✋ RIGHT HAND:")
print("   • Move = Cursor")
print("   • Pinch & Move UP/DOWN = Volume")
print("")
print("👆 LEFT HAND:")
print("   • Pinch = Click")
print("")
print("👍 BOTH HANDS:")
print("   • Thumbs up = Exit")
print("=" * 50)

while True:
    success, img = cap.read()
    if not success:
        break
    
    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    
    right_hand = None
    left_hand = None
    
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            if is_right_hand(hand_landmarks):
                right_hand = hand_landmarks
            else:
                left_hand = hand_landmarks
    
    # Exit gesture
    if right_hand and left_hand:
        if is_thumbs_up(right_hand) and is_thumbs_up(left_hand):
            if not exit_triggered:
                cap.release()
                cv2.destroyAllWindows()
                detector.close()
                sys.exit()
            exit_triggered = True
        else:
            exit_triggered = False
    
    # Right hand - Cursor & Volume
    if right_hand:
        hand_x, hand_y = get_hand_center(right_hand)
        current_x = hand_x * w
        current_y = hand_y * h
        
        pinch_dist = get_pinch_distance(right_hand)
        is_pinching = pinch_dist < VOLUME_PINCH_THRESHOLD
        current_time = time.time()
        
        # Volume control when pinching
        if is_pinching:
            if not was_right_pinching:
                volume_pinch_start_y = current_y
            else:
                if volume_pinch_start_y is not None and (current_time - last_volume_time) > 0.1:
                    delta_y = current_y - volume_pinch_start_y
                    if abs(delta_y) > 30:
                        if delta_y < 0:
                            pyautogui.press('volumeup')
                        else:
                            pyautogui.press('volumedown')
                        volume_pinch_start_y = current_y
                        last_volume_time = current_time
            
            was_right_pinching = True
            draw_hand(img, right_hand, h, w, (0, 255, 0))
            cv2.putText(img, "VOLUME", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Cursor movement
        else:
            if last_rx is not None:
                delta_x = (current_x - last_rx) * SENSITIVITY
                delta_y = (current_y - last_ry) * SENSITIVITY
                
                new_x = cursor_x + delta_x
                new_y = cursor_y + delta_y
                
                new_x = max(10, min(screen_w - 10, new_x))
                new_y = max(10, min(screen_h - 10, new_y))
                
                cursor_x = new_x
                cursor_y = new_y
                
                pyautogui.moveTo(cursor_x, cursor_y)
            
            volume_pinch_start_y = None
            was_right_pinching = False
            draw_hand(img, right_hand, h, w, (0, 255, 0))
        
        last_rx = current_x
        last_ry = current_y
    
    else:
        last_rx = None
        last_ry = None
        was_right_pinching = False
    
    # Left hand - Click
    if left_hand:
        pinch_dist = get_pinch_distance(left_hand)
        is_pinching = pinch_dist < PINCH_THRESHOLD
        current_time = time.time()
        
        if is_pinching and not was_left_pinching:
            if (current_time - last_click_time) > CLICK_COOLDOWN:
                pyautogui.click()
                last_click_time = current_time
        
        was_left_pinching = is_pinching
        color = (0, 0, 255) if is_pinching else (255, 150, 0)
        draw_hand(img, left_hand, h, w, color)
    
    else:
        was_left_pinching = False
    
    cv2.imshow("Gesture Control", img)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
detector.close()