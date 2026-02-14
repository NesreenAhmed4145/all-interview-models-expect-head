import cv2
import mediapipe as mp
import pickle
import numpy as np
import math
from collections import Counter

# Load models once at import
HAND_MODEL_PATH = 'hand_gesture_model.pkl'
BODY_MODEL_PATH = 'body_language_model.pkl'

try:
    with open(HAND_MODEL_PATH, 'rb') as f: hand_model = pickle.load(f)
except: hand_model = None

try:
    with open(BODY_MODEL_PATH, 'rb') as f: body_model = pickle.load(f)
except: body_model = None

def calculate_distance(point1, point2, w, h):
    x1, y1 = point1.x * w, point1.y * h
    x2, y2 = point2.x * w, point2.y * h
    return int(np.sqrt((x2 - x1)**2 + (y2 - y1)**2))

def analyze_body_hand(video_path):
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
    pose = mp_pose.Pose(min_detection_confidence=0.5)

    cap = cv2.VideoCapture(video_path)
    
    # Stats Containers
    hand_stats = {"open_count": 0, "clasped_count": 0, "total_speed": 0, "speed_samples": 0}
    body_stats = {"predictions": [], "openness": [], "alignment": []}
    
    # Seeking Strategy
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Analyze roughly 40 frames distributed across the video
    indices = np.linspace(0, total_frames-1, 40, dtype=int) if total_frames > 40 else range(total_frames)

    prev_wrist = None
    
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret: continue
        
        # Optimization: Resize frame
        target_w = 480
        h, w, _ = frame.shape
        scale = target_w / w
        frame = cv2.resize(frame, (target_w, int(h * scale)))
        curr_h, curr_w, _ = frame.shape
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # --- Hands ---
        res_hand = hands.process(img_rgb)
        if res_hand.multi_hand_landmarks:
            for hl in res_hand.multi_hand_landmarks:
                # Speed calculation logic
                wrist = hl.landmark[0]
                if prev_wrist:
                    dist = math.sqrt((wrist.x - prev_wrist.x)**2 + (wrist.y - prev_wrist.y)**2)
                    hand_stats["total_speed"] += dist
                    hand_stats["speed_samples"] += 1
                prev_wrist = wrist
                
                # ML Hand Prediction
                if hand_model:
                    row = []
                    for lm in hl.landmark:
                        row.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
                    try:
                        pred = hand_model.predict([row])[0]
                        if "Open" in pred: hand_stats["open_count"] += 1
                        else: hand_stats["clasped_count"] += 1
                    except: pass
        
        # --- Body ---
        res_pose = pose.process(img_rgb)
        if res_pose.pose_landmarks:
            lm = res_pose.pose_landmarks.landmark
            
            # Openness
            sh_w = calculate_distance(lm[11], lm[12], curr_w, curr_h)
            el_w = calculate_distance(lm[13], lm[14], curr_w, curr_h)
            ratio = el_w / (sh_w + 1e-6)
            body_stats["openness"].append("Open" if ratio > 1.6 else "Closed")
            
            # Alignment (Balance)
            body_stats["alignment"].append("Balanced" if abs(lm[11].y - lm[12].y) < 0.05 else "Leaning")
            
            # ML Body Prediction
            if body_model:
                row = []
                nose = lm[0]
                # Extract upper body landmarks (0-22) relative to nose
                for p in lm[:23]: 
                    row.extend([p.x-nose.x, p.y-nose.y, p.z-nose.z, p.visibility])
                try:
                    pred = body_model.predict([row])[0]
                    body_stats["predictions"].append(pred)
                except: pass

    cap.release()

    # --- Calculations ---
    total_h = hand_stats["open_count"] + hand_stats["clasped_count"] or 1
    total_b = len(body_stats["predictions"]) or 1
    
    # Body specific counts
    counts = Counter(body_stats["predictions"])
    face_touches = counts.get("Touching Face", 0)
    crossed_arms = counts.get("Crossed Arms", 0)

    # 🔥 Engagement Score Calculation
    # Based on frequency of 'Explaining' and 'Raised Hand' postures detected by ML model
    # If the model doesn't output these exact classes, score will be 0 (or rely on hand speed/openness if you prefer)
    positive_actions = counts.get("Explaining", 0) + counts.get("Raised Hand", 0)
    
    # Calculate ratio (0.0 to 1.0)
    eng_ratio = positive_actions / total_b
    
    # Convert to percentage score (capped at 100%)
    # You can weigh it: e.g., if > 30% frames are engaging, score is high.
   

    return {
        "hand": {
            "open_score": round((hand_stats["open_count"]/total_h)*100),
            "clasped_score": round((hand_stats["clasped_count"]/total_h)*100),
            "average_speed": round(hand_stats["total_speed"]/(hand_stats["speed_samples"] or 1), 2)
        },
        "body": {
            "engagement_score": round(eng_ratio, 2),  # ✅ Added Engagement Score
            "crossed_arms_detected": crossed_arms,
            "face_touch_count": face_touches,
            "body_openness": Counter(body_stats["openness"]).most_common(1)[0][0] if body_stats["openness"] else "Normal",
            "posture_balance": f"{round((body_stats['alignment'].count('Balanced')/total_b)*100)}%"
        }
    }