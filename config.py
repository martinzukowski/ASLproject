"""Project-wide settings for ASL detection and easter-egg combos."""

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# MediaPipe — lower presence helps pick up a second hand in frame
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.4
MIN_TRACKING_CONFIDENCE = 0.4

# Sign detection — sign must hold steady this long before registering
SIGN_HOLD_MS = 400
# Same sign cannot register again within this window
SIGN_DEBOUNCE_MS = 600
# Pause with no letter this long starts a new word
WORD_GAP_MS = 2000

# Heuristic thresholds (tune these while testing)
FINGER_EXTENDED_RATIO = 1.05
FINGER_CURLED_RATIO = 0.95
FINGERTIP_CLUSTER_THRESHOLD = 0.08
FINGERS_SPREAD_THRESHOLD = 0.18
INDEX_MIDDLE_CROSS_THRESHOLD = 0.06
INDEX_MIDDLE_TOGETHER_THRESHOLD = 0.05
THUMB_INDEX_TOUCH_THRESHOLD = 0.06
THUMB_MIDDLE_TOUCH_THRESHOLD = 0.08
C_PARTIAL_FINGER_MIN = 3

# Practice mode — cycles through implemented ASL letters as prompts
PRACTICE_MODE = True

# Hidden Naruto easter eggs (not shown in the UI)
NARUTO_COMBOS: dict[str, list[str]] = {
    "Fireball Jutsu": ["tiger", "boar", "rat"],
}
NARUTO_COMBO_WINDOW_MS = 5000

# Shadow Clone — two-phase: both hands apart (charge), then merge (occlusion-tolerant)
SHADOW_CLONE_PAIR_HOLD_MS = 400
SHADOW_CLONE_MERGE_WINDOW_MS = 2000
SHADOW_CLONE_MERGE_HOLD_MS = 300
SHADOW_CLONE_APART_MIN = 0.10
SHADOW_CLONE_APART_MAX = 0.45
SHADOW_CLONE_MERGE_DISTANCE = 0.22
SHADOW_CLONE_VERY_CLOSE_DISTANCE = 0.14
SHADOW_CLONE_AXIS_ANGLE_MIN = 55
SHADOW_CLONE_AXIS_ANGLE_MAX = 125
SHADOW_CLONE_CENTER_X_MAX = 0.22
SHADOW_CLONE_CENTER_Y_MAX = 0.28
SHADOW_CLONE_COOLDOWN_MS = 3000

# Overlay durations
FIREBALL_DURATION_MS = 1500
SHADOW_CLONE_DURATION_MS = 2500
