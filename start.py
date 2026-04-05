import cv2
import mediapipe as mp
import time
import urllib.request
from pathlib import Path
import math
import random
import pygame

# import pygame # TODO: Uncomment when ready to add music

from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python import vision

# MediaPipe Tasks requires an external model file.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")


def ensure_model_file() -> None:
    if MODEL_PATH.exists():
        return

    print(f"Downloading hand model to: {MODEL_PATH}")
    tmp_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(MODEL_PATH)


def to_pixel_coords(frame, landmark):
    h, w = frame.shape[:2]
    x = int(max(0.0, min(1.0, landmark.x)) * (w - 1))
    y = int(max(0.0, min(1.0, landmark.y)) * (h - 1))
    return x, y


def to_pixel_coords_xy(frame, x_norm: float, y_norm: float):
    h, w = frame.shape[:2]
    x = int(max(0.0, min(1.0, x_norm)) * (w - 1))
    y = int(max(0.0, min(1.0, y_norm)) * (h - 1))
    return x, y


def draw_hand(frame, hand_landmarks) -> None:
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start_idx = conn.start
        end_idx = conn.end
        x1, y1 = to_pixel_coords(frame, hand_landmarks[start_idx])
        x2, y2 = to_pixel_coords(frame, hand_landmarks[end_idx])
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for lm in hand_landmarks:
        x, y = to_pixel_coords(frame, lm)
        cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)


def rotate_and_scale_rgba(image_rgba, angle_degrees: float, scale: float):
    h, w = image_rgba.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_degrees, scale)

    cos = abs(m[0, 0])
    sin = abs(m[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    m[0, 2] += (new_w / 2.0) - center[0]
    m[1, 2] += (new_h / 2.0) - center[1]

    return cv2.warpAffine(
        image_rgba,
        m,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def overlay_rgba(background_bgr, overlay_rgba, top_left_x: int, top_left_y: int) -> None:
    bg_h, bg_w = background_bgr.shape[:2]
    oh, ow = overlay_rgba.shape[:2]

    x1 = max(top_left_x, 0)
    y1 = max(top_left_y, 0)
    x2 = min(top_left_x + ow, bg_w)
    y2 = min(top_left_y + oh, bg_h)

    if x1 >= x2 or y1 >= y2:
        return

    overlay_x1 = x1 - top_left_x
    overlay_y1 = y1 - top_left_y
    overlay_x2 = overlay_x1 + (x2 - x1)
    overlay_y2 = overlay_y1 + (y2 - y1)

    roi = background_bgr[y1:y2, x1:x2]
    overlay_crop = overlay_rgba[overlay_y1:overlay_y2, overlay_x1:overlay_x2]

    if overlay_crop.shape[2] == 4:
        alpha = overlay_crop[:, :, 3].astype(float) / 255.0
        alpha = alpha[:, :, None]
        overlay_rgb = overlay_crop[:, :, :3].astype(float)
        roi[:] = (overlay_rgb * alpha + roi.astype(float) * (1.0 - alpha)).astype(roi.dtype)
    else:
        roi[:] = overlay_crop[:, :, :3]


def is_fist(hand_landmarks):
    """
    Checks if the hand is making a fist using distance to the wrist.
    This makes the detection rotation-invariant (works even if tilted).
    """
    wrist = hand_landmarks[0]
    tips = [8, 12, 16, 20] # Index, Middle, Ring, Pinky Tips
    mcps = [5, 9, 13, 17]  # Corresponding Knuckles
    
    curled_fingers = 0
    for tip_idx, mcp_idx in zip(tips, mcps):
        tip = hand_landmarks[tip_idx]
        mcp = hand_landmarks[mcp_idx]
        
        # Calculate distance from tip to wrist, and knuckle to wrist
        dist_tip = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        dist_mcp = math.hypot(mcp.x - wrist.x, mcp.y - wrist.y)
        
        # If the fingertip is closer to the wrist than the knuckle is, it's curled!
        if dist_tip < dist_mcp:
            curled_fingers += 1
            
    # Require at least 3 fingers to be curled (gives a little leeway for tracking errors)
    return curled_fingers >= 3


def main() -> None:
    ensure_model_file()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera.")
        landmarker.close()
        return

    for _ in range(10):
        ok, _frame = cap.read()
        if ok:
            break
        time.sleep(0.05)

    # Make sure 'bouquet.png' is in the same directory!
    bouquet_img = cv2.imread("bouquet.png", cv2.IMREAD_UNCHANGED)
    if bouquet_img is not None and bouquet_img.ndim == 3 and bouquet_img.shape[2] == 3:
        bouquet_img = cv2.cvtColor(bouquet_img, cv2.COLOR_BGR2BGRA)

    bouquet_visible = False
    music_started = False

    sparkles = []
    
    # State variables for smooth animation
    current_x = 0.0
    current_y = 0.0
    current_angle = 0.0
    current_scale = 1.0

    last_timestamp_ms = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            timestamp_ms = time.monotonic_ns() // 1_000_000
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            show_surprise = False
            target_x = None
            target_y = None
            target_angle_deg = 0.0
            target_scale = 1.0

            hand_landmarks_list = getattr(results, "hand_landmarks", None) or []
            if hand_landmarks_list:
                for hand_landmarks in hand_landmarks_list:
                    # Comment this out if you want to hide the green tracking lines!
                    draw_hand(frame, hand_landmarks)

                    if is_fist(hand_landmarks):
                        show_surprise = True
                        wrist = hand_landmarks[0]
                        index_mcp = hand_landmarks[5]
                        pinky_mcp = hand_landmarks[17]
                        middle_mcp = hand_landmarks[9]

                        cx = (wrist.x + index_mcp.x + pinky_mcp.x) / 3.0
                        cy = (wrist.y + index_mcp.y + pinky_mcp.y) / 3.0
                        target_x, target_y = to_pixel_coords_xy(frame, cx, cy)

                        # FIX 1: Map the bouquet scale directly to the palm width dynamically
                        palm_w_px = math.hypot(
                            (index_mcp.x - pinky_mcp.x) * frame.shape[1],
                            (index_mcp.y - pinky_mcp.y) * frame.shape[0],
                        )
                        if bouquet_img is not None:
                            # Adjust "5.0" if the bouquet is still too small or big
                            base_scale = (palm_w_px * 5.0) / max(1, bouquet_img.shape[1])
                            target_scale = max(0.1, min(10.0, base_scale))

                        # FIX 2: Negative math.atan2 fixes the mirror inversion rotation bug
                        dx = (middle_mcp.x - wrist.x) * frame.shape[1]
                        dy = (middle_mcp.y - wrist.y) * frame.shape[0]
                        target_angle_deg = -math.degrees(math.atan2(dy, dx)) - 90.0

                        break

            if show_surprise and bouquet_img is not None and target_x is not None and target_y is not None:
                if not bouquet_visible:
                    bouquet_visible = True

                    if not music_started:
                        music_started = True
                        print("🎵 [PLACEHOLDER] Play romantic background music here!")
                        pygame.mixer.init()
                        pygame.mixer.music.load("romantic_song.mp3")
                        pygame.mixer.music.play(-1)

                    # Start it slightly off-screen or tiny so it "pops" in
                    current_x = target_x
                    current_y = target_y + 100.0
                    current_scale = 0.1 
                    current_angle = target_angle_deg

                # Smoothly interpolate position, scale, and rotation
                follow_speed = 0.25
                current_x += (target_x - current_x) * follow_speed
                current_y += (target_y - current_y) * follow_speed
                current_scale += (target_scale - current_scale) * follow_speed
                current_angle += (target_angle_deg - current_angle) * follow_speed

                transformed = rotate_and_scale_rgba(bouquet_img, current_angle, current_scale)
                th, tw = transformed.shape[:2]

                top_left_x = int(current_x - (tw / 2.0))
                top_left_y = int(current_y - th)
                overlay_rgba(frame, transformed, top_left_x, top_left_y)

                bouquet_x = int(current_x)
                bouquet_y = int(current_y - (th / 2.0))

                if random.random() < 0.4:
                    sparkle_x = bouquet_x + random.randint(-40, 40)
                    sparkle_y = bouquet_y + random.randint(-40, 40)
                    sparkle_radius = random.randint(2, 5)
                    sparkle_speed_y = random.uniform(-8.0, -3.0)
                    sparkle_speed_x = random.uniform(-2.0, 2.0)
                    sparkle_color = random.choice([(0, 215, 255), (203, 192, 255)])
                    sparkles.append(
                        [
                            float(sparkle_x),
                            float(sparkle_y),
                            float(sparkle_radius),
                            float(sparkle_speed_y),
                            float(sparkle_speed_x),
                            sparkle_color,
                        ]
                    )

                cv2.putText(
                    frame,
                    "Happy Monthsary! <3",
                    (52, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 0, 0),
                    5,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "Happy Monthsary! <3",
                    (50, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA,
                )
            else:
                if music_started:
                    music_started = False
                    pygame.mixer.music.stop()
                bouquet_visible = False

            for sparkle in sparkles[:]:
                sparkle[0] += sparkle[4]
                sparkle[1] += sparkle[3]
                sparkle[2] -= 0.1

                if sparkle[2] <= 0:
                    sparkles.remove(sparkle)
                else:
                    cv2.circle(
                        frame,
                        (int(sparkle[0]), int(sparkle[1])),
                        max(1, int(sparkle[2])),
                        sparkle[5],
                        -1,
                    )

            cv2.imshow("Surprise!", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

if __name__ == "__main__":
    main()