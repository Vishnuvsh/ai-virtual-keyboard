"""
AI Virtual Keyboard using OpenCV, MediaPipe, and pynput.
Developed with high-precision hand tracking, dynamic visual aesthetics,
and robust debouncing for real-time virtual typing.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import math
import re
from pynput.keyboard import Controller, Key

# =====================================================================
# CONFIGURATION PARAMETERS & DESIGN SYSTEM TOKENS
# =====================================================================
CAMERA_INDEX = 0             # Camera index (0 for default webcam)
FRAME_WIDTH = 1280           # Request 720p HD resolution for optimal workspace
FRAME_HEIGHT = 720

CLICK_THRESHOLD = 40         # Distance (in pixels) between Index (8) & Middle (12) tips to trigger click
DEBOUNCE_DELAY = 0.35        # Minimum delay (seconds) between distinct key presses
AUTO_REPEAT_DELAY = 0.65     # Delay (seconds) before holding a key triggers auto-repeat
AUTO_REPEAT_INTERVAL = 0.18  # Interval (seconds) between repeated presses while holding a key

# Color Palette (BGR format for OpenCV) - Premium Dark Mode & Glassmorphism Aesthetics
BG_NORMAL  = (50, 40, 35)    # Slate dark charcoal background
BG_SPECIAL = (75, 55, 45)    # Slightly accented slate for special keys (CAPS, SHIFT, ENTER)
BG_SUGGEST = (90, 65, 35)    # Sleek Dark Teal/Navy accent for AI Suggestions
BG_HOVER   = (220, 168, 30)  # Vibrant Cyan-Blue highlight when hovering
BG_CLICKED = (50, 205, 50)   # Vibrant Lime Green highlight when clicking

BORDER_NORMAL  = (130, 120, 110)
BORDER_HOVER   = (255, 255, 255)
BORDER_CLICKED = (255, 255, 255)

# Curated Vocabulary for AI Smart Word Prediction
COMMON_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
    "people", "into", "year", "your", "good", "some", "could", "them", "see", "other",
    "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",
    "hello", "world", "python", "virtual", "keyboard", "ai", "deepmind", "google", "opencv", "mediapipe",
    "thanks", "please", "welcome", "yes", "no", "ok", "great", "awesome", "project", "code",
    "malayalam", "english", "computer", "laptop", "screen", "typing", "system", "feature", "smart", "test",
    "complete", "working", "ready", "file", "open", "save", "delete", "help", "problem", "solution",
    "good", "morning", "night", "friend", "happy", "love", "awesome", "today", "tomorrow", "vishnu","AI"
]

TEXT_NORMAL  = (245, 245, 245)
TEXT_HOVER   = (15, 15, 15)  # Dark text on bright cyan background for maximum contrast
TEXT_CLICKED = (15, 15, 15)  # Dark text on bright green background

# Symbol mapping for when SHIFT is active
SHIFT_MAP = {
    '1': '!', '2': '@', '3': '#', '4': '$', '5': '%',
    '6': '^', '7': '&', '8': '*', '9': '(', '0': ')',
    '-': '_', '=': '+', '[': '{', ']': '}', ';': ':',
    "'": '"', ',': '<', '.': '>', '/': '?'
}


class Button:
    """Represents an interactive virtual keyboard button on the screen."""
    def __init__(self, pos, text, size=(78, 70), special=False, is_suggestion=False):
        self.pos = pos        # (x, y) top-left coordinate
        self.size = size      # (width, height)
        self.text = text
        self.special = special
        self.is_suggestion = is_suggestion
        self.is_hovered = False
        self.is_clicked = False
        self.last_click_time = 0.0

    def is_inside(self, x, y):
        """Check if pixel coordinate (x, y) falls within button bounding box."""
        if self.is_suggestion and not self.text:
            return False
        return self.pos[0] <= x <= self.pos[0] + self.size[0] and \
               self.pos[1] <= y <= self.pos[1] + self.size[1]

    def draw_background(self, img, is_active_toggle=False):
        """Draws the solid background fill onto an overlay image for transparency blending."""
        if self.is_suggestion and not self.text:
            return
        x, y = self.pos
        w, h = self.size
        
        # Check if button recently clicked for green flash feedback
        if time.time() - self.last_click_time < 0.15 or self.is_clicked:
            color = BG_CLICKED
        elif self.is_hovered or is_active_toggle:
            color = BG_HOVER
        elif self.is_suggestion:
            color = BG_SUGGEST
        else:
            color = BG_SPECIAL if self.special else BG_NORMAL
            
        cv2.rectangle(img, (x, y), (x + w, y + h), color, cv2.FILLED)

    def draw_text_and_border(self, img, display_text=None, is_active_toggle=False):
        """Draws crisp borders and anti-aliased text directly onto the main frame."""
        if self.is_suggestion and not self.text:
            return
        x, y = self.pos
        w, h = self.size
        
        text_to_show = display_text if display_text is not None else self.text
        
        # Determine styling state
        if time.time() - self.last_click_time < 0.15 or self.is_clicked:
            border_color = BORDER_CLICKED
            text_color = TEXT_CLICKED
            thickness = 3
        elif self.is_hovered or is_active_toggle:
            border_color = BORDER_HOVER
            text_color = TEXT_HOVER
            thickness = 2
        else:
            border_color = BORDER_NORMAL
            text_color = TEXT_NORMAL
            thickness = 1
            
        # Draw border
        cv2.rectangle(img, (x, y), (x + w, y + h), border_color, thickness)
        
        # Calculate optimal font scale and position for perfect centering
        font = cv2.FONT_HERSHEY_SIMPLEX
        if len(text_to_show) > 6:
            font_scale = 0.50
        elif len(text_to_show) > 3:
            font_scale = 0.60
        else:
            font_scale = 0.75
            
        font_thickness = 2 if font_scale > 0.60 else 1
        
        text_size = cv2.getTextSize(text_to_show, font, font_scale, font_thickness)[0]
        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2
        
        cv2.putText(img, text_to_show, (text_x, text_y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)


class VirtualKeyboard:
    """Manages keyboard layout, state transitions, MediaPipe hand interaction, and OS key dispatch."""
    def __init__(self):
        self.keyboard_controller = Controller()
        self.buttons = []
        self.suggestion_buttons = []
        self.caps_lock = False
        self.shift_active = False
        self.typed_text = ""
        
        # Debouncing & State Machine variables
        self.last_click_time = 0.0
        self.first_hold_time = 0.0
        self.can_click = True
        self.active_button = None
        
        # Hand Gesture Recognition variables
        self.last_gesture_time = 0.0
        self.last_gesture_name = ""
        self.hand_x_history = []
        
        self.create_suggestions()
        self.create_layout()
        self.update_suggestions()

    def create_suggestions(self):
        """Constructs 4 dynamic suggestion buttons above the main keyboard."""
        w_sug, h_sug = 265, 36
        gap_x = 12
        start_y = 102
        total_w = 4 * w_sug + 3 * gap_x
        start_x = (FRAME_WIDTH - total_w) // 2
        
        for i in range(4):
            x = start_x + i * (w_sug + gap_x)
            self.suggestion_buttons.append(Button((x, start_y), "", size=(w_sug, h_sug), is_suggestion=True))

    def create_layout(self):
        """Constructs the QWERTY layout grid with ergonomic spacing."""
        layout_def = [
            ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-", "=", "BACKSPACE"],
            ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P", "[", "]"],
            ["CAPS", "A", "S", "D", "F", "G", "H", "J", "K", "L", ";", "'", "ENTER"],
            ["SHIFT", "Z", "X", "C", "V", "B", "N", "M", ",", ".", "/", "CLEAR"],
            ["SPACE"]
        ]
        
        # Layout dimensions
        w_default, h_default = 78, 70
        gx, gy = 8, 12
        start_y = 148
        
        for row_idx, row_keys in enumerate(layout_def):
            y = start_y + row_idx * (h_default + gy)
            
            # Calculate total row width for horizontal centering
            row_width = 0
            key_widths = []
            for key in row_keys:
                if key == "BACKSPACE": kw = 150
                elif key == "CAPS":    kw = 108
                elif key == "ENTER":   kw = 120
                elif key == "SHIFT":   kw = 128
                elif key == "CLEAR":   kw = 136
                elif key == "SPACE":   kw = 540
                else:                  kw = w_default
                key_widths.append(kw)
                row_width += kw + gx
            row_width -= gx  # Remove trailing gap
            
            # Stagger alignment like a mechanical keyboard
            start_x = (FRAME_WIDTH - row_width) // 2
            if row_idx == 1: start_x += 20
            
            x = start_x
            for key_idx, key in enumerate(row_keys):
                kw = key_widths[key_idx]
                special_flag = len(key) > 1 and key != "SPACE"
                self.buttons.append(Button((x, y), key, size=(kw, h_default), special=special_flag))
                x += kw + gx

    def get_suggestions(self):
        """Computes top word suggestions based on the currently typed prefix."""
        words = re.split(r'[^a-zA-Z0-9]', self.typed_text)
        prefix = words[-1].lower() if words else ""
        
        if not prefix:
            return ["I", "The", "Hello", "Thanks"]
            
        matches = [w for w in COMMON_WORDS if w.startswith(prefix) and w.lower() != prefix]
        if len(matches) < 4:
            sub_matches = [w for w in COMMON_WORDS if prefix in w and w not in matches and w.lower() != prefix]
            matches.extend(sub_matches)
            
        results = matches[:4]
        if words[-1] and words[-1][0].isupper():
            results = [w.capitalize() for w in results]
        elif self.caps_lock:
            results = [w.upper() for w in results]
            
        while len(results) < 4:
            results.append("")
        return results

    def update_suggestions(self):
        """Updates text labels on the suggestion bar."""
        sugs = self.get_suggestions()
        for idx, btn in enumerate(self.suggestion_buttons):
            btn.text = sugs[idx]

    def get_display_char(self, text):
        """Returns the character to display on key face based on shift/caps state."""
        if len(text) > 1:
            return text  # Special labels like BACKSPACE, ENTER stay unchanged
        if self.shift_active:
            if text.isalpha():
                return text.upper()
            return SHIFT_MAP.get(text, text)
        elif self.caps_lock:
            if text.isalpha():
                return text.upper()
            return text.lower() if text.isalpha() else text
        else:
            return text.lower() if text.isalpha() else text

    def trigger_key(self, button):
        """Dispatches key event to OS via pynput and updates on-screen dynamic text."""
        button.last_click_time = time.time()
        text = button.text
        
        try:
            if button.is_suggestion:
                word_to_insert = button.text + " "
                words = re.split(r'[^a-zA-Z0-9]', self.typed_text)
                prefix = words[-1] if words else ""
                
                # Send backspaces to erase unfinished prefix in active OS window
                for _ in range(len(prefix)):
                    self.keyboard_controller.press(Key.backspace)
                    self.keyboard_controller.release(Key.backspace)
                # Send completed word + trailing space to active OS window
                for char in word_to_insert:
                    self.keyboard_controller.press(char)
                    self.keyboard_controller.release(char)
                
                if len(prefix) > 0:
                    self.typed_text = self.typed_text[:-len(prefix)] + word_to_insert
                else:
                    self.typed_text += word_to_insert
                self.update_suggestions()
                return

            if text in ["BACKSPACE", "<-"]:
                self.keyboard_controller.press(Key.backspace)
                self.keyboard_controller.release(Key.backspace)
                self.typed_text = self.typed_text[:-1]
            elif text == "ENTER":
                self.keyboard_controller.press(Key.enter)
                self.keyboard_controller.release(Key.enter)
                self.typed_text += " "
            elif text == "SPACE":
                self.keyboard_controller.press(Key.space)
                self.keyboard_controller.release(Key.space)
                self.typed_text += " "
            elif text == "CLEAR":
                self.typed_text = ""
            elif text == "CAPS":
                self.caps_lock = not self.caps_lock
            elif text == "SHIFT":
                self.shift_active = not self.shift_active
            else:
                char_to_type = self.get_display_char(text)
                self.keyboard_controller.press(char_to_type)
                self.keyboard_controller.release(char_to_type)
                self.typed_text += char_to_type
                
                # One-shot shift reset after typing a character
                if self.shift_active:
                    self.shift_active = False
            self.update_suggestions()
        except Exception as e:
            print(f"[WARNING] OS Keyboard dispatch failed for '{text}': {e}")

    def process_hand(self, frame, hand_landmarks):
        """Analyzes hand landmarks, highlights hover states, and processes pinch gestures."""
        h, w, _ = frame.shape
        
        # Extract Index finger tip (Landmark 8) and Middle finger tip (Landmark 12)
        x8, y8   = int(hand_landmarks.landmark[8].x * w),  int(hand_landmarks.landmark[8].y * h)
        x12, y12 = int(hand_landmarks.landmark[12].x * w), int(hand_landmarks.landmark[12].y * h)
        
        # Calculate Euclidean distance between index and middle finger tips
        distance = math.hypot(x8 - x12, y8 - y12)
        mid_x, mid_y = (x8 + x12) // 2, (y8 + y12) // 2
        
        # Visual pointer markers for user guidance
        cv2.circle(frame, (x8, y8), 11, (255, 255, 0), cv2.FILLED)  # Cyan pointer on Index tip
        cv2.circle(frame, (x8, y8), 4,  (255, 255, 255), cv2.FILLED)
        cv2.circle(frame, (x12, y12), 11, (255, 0, 255), cv2.FILLED) # Magenta trigger on Middle tip
        cv2.circle(frame, (x12, y12), 4,  (255, 255, 255), cv2.FILLED)
        
        # --- HAND GESTURE SHORTCUTS RECOGNITION ---
        x4, y4   = int(hand_landmarks.landmark[4].x * w),  int(hand_landmarks.landmark[4].y * h)   # Thumb tip
        y3       = int(hand_landmarks.landmark[3].y * h)
        y2       = int(hand_landmarks.landmark[2].y * h)
        y5       = int(hand_landmarks.landmark[5].y * h)   # Index MCP (knuckle)
        
        y6       = int(hand_landmarks.landmark[6].y * h)   # Index PIP
        y10      = int(hand_landmarks.landmark[10].y * h)  # Middle PIP
        y14      = int(hand_landmarks.landmark[14].y * h)  # Ring PIP
        y18      = int(hand_landmarks.landmark[18].y * h)  # Pinky PIP
        
        y16      = int(hand_landmarks.landmark[16].y * h)  # Ring tip
        y20      = int(hand_landmarks.landmark[20].y * h)  # Pinky tip
        
        x9, y9   = int(hand_landmarks.landmark[9].x * w),  int(hand_landmarks.landmark[9].y * h)   # Palm center
        
        # Check finger folded states (tip y lower on screen than PIP joint y)
        index_folded  = y8 > y6 + 5
        middle_folded = y12 > y10 + 5
        ring_folded   = y16 > y14 + 5
        pinky_folded  = y20 > y18 + 5
        all_four_folded = index_folded and middle_folded and ring_folded and pinky_folded
        
        current_time = time.time()
        
        # 1. Thumbs Up Gesture -> ENTER
        thumb_upright = (y4 < y3 < y2) and (y4 < y5 - 20) and (y4 < y9 - 30)
        if all_four_folded and thumb_upright:
            if current_time - self.last_gesture_time > 1.2:
                self.keyboard_controller.press(Key.enter)
                self.keyboard_controller.release(Key.enter)
                self.typed_text += " "
                self.update_suggestions()
                self.last_gesture_name = "THUMBS UP -> ENTER KEY"
                self.last_gesture_time = current_time
                
        # 2. Fist Gesture -> CLEAR ALL
        elif all_four_folded and not thumb_upright and (y4 > y6 - 20):
            if current_time - self.last_gesture_time > 1.2:
                self.typed_text = ""
                self.update_suggestions()
                self.last_gesture_name = "FIST -> CLEAR ALL TEXT"
                self.last_gesture_time = current_time
                
        # 3. Victory 'V' Sign -> BACKSPACE (Index & Middle wide apart, Ring & Pinky folded)
        elif not index_folded and not middle_folded and ring_folded and pinky_folded and distance > 110:
            if current_time - self.last_gesture_time > 0.65:
                self.keyboard_controller.press(Key.backspace)
                self.keyboard_controller.release(Key.backspace)
                self.typed_text = self.typed_text[:-1]
                self.update_suggestions()
                self.last_gesture_name = "VICTORY 'V' -> BACKSPACE"
                self.last_gesture_time = current_time
                
        # 4. Rock Sign (Spiderman) -> CAPS LOCK Toggle (Index & Pinky up, Middle & Ring folded)
        elif not index_folded and middle_folded and ring_folded and not pinky_folded:
            if current_time - self.last_gesture_time > 1.2:
                self.caps_lock = not self.caps_lock
                self.update_suggestions()
                self.last_gesture_name = f"ROCK SIGN -> CAPS LOCK {'ON' if self.caps_lock else 'OFF'}"
                self.last_gesture_time = current_time
                    
        # Draw Gesture Notification Banner if active
        if current_time - self.last_gesture_time < 1.2:
            cv2.rectangle(frame, (280, 210), (1000, 275), (0, 140, 255), cv2.FILLED)
            cv2.rectangle(frame, (280, 210), (1000, 275), (255, 255, 255), 2)
            cv2.putText(frame, f"GESTURE: {self.last_gesture_name}!", (310, 252),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        # --- END OF GESTURE SHORTCUTS ---
        
        # Prevent accidental button clicks when hand is in any gesture state or fingers are folded
        if all_four_folded or (index_folded and middle_folded) or (middle_folded and ring_folded) or (ring_folded and pinky_folded and distance > 100):
            self.can_click = True
            self.active_button = None
            return
        
        hovered_any = False
        all_interactive = self.buttons + [b for b in self.suggestion_buttons if b.text]
        for button in all_interactive:
            if button.is_inside(x8, y8):
                button.is_hovered = True
                hovered_any = True
                
                # Draw interactive feedback line between index and middle finger tips
                if distance < CLICK_THRESHOLD:
                    line_color = (50, 205, 50)  # Bright Green when pinched
                    cv2.line(frame, (x8, y8), (x12, y12), line_color, 3, cv2.LINE_AA)
                    cv2.circle(frame, (mid_x, mid_y), 8, line_color, cv2.FILLED)
                    cv2.putText(frame, f"CLICK! ({int(distance)})", (mid_x - 35, mid_y - 18), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2, cv2.LINE_AA)
                    
                    current_time = time.time()
                    time_since_last = current_time - self.last_click_time
                    
                    # Debouncing & Auto-Repeat State Machine
                    if self.can_click and (time_since_last > DEBOUNCE_DELAY):
                        self.trigger_key(button)
                        self.last_click_time = current_time
                        self.first_hold_time = current_time
                        self.can_click = False
                        self.active_button = button
                    elif (not self.can_click) and (self.active_button == button):
                        # Handle auto-repeat when key held down
                        if current_time - self.first_hold_time > AUTO_REPEAT_DELAY:
                            if time_since_last > AUTO_REPEAT_INTERVAL:
                                self.trigger_key(button)
                                self.last_click_time = current_time
                else:
                    # Hovering but fingers open
                    line_color = (0, 220, 255)  # Yellow/Cyan line showing distance
                    cv2.line(frame, (x8, y8), (x12, y12), line_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, (mid_x, mid_y), 4, line_color, cv2.FILLED)
                    cv2.putText(frame, f"dist: {int(distance)}", (mid_x - 20, mid_y - 12), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
                break
                
        # Reset click permission when fingers are moved apart (unpinched)
        if distance > CLICK_THRESHOLD + 8:
            self.can_click = True
            self.active_button = None

    def draw_keyboard(self, frame):
        """Renders the virtual keyboard with semi-transparent background blending."""
        # 1. Draw solid button backgrounds onto an overlay image
        overlay = frame.copy()
        for button in self.buttons + self.suggestion_buttons:
            is_toggle_on = (button.text == "CAPS" and self.caps_lock) or \
                           (button.text == "SHIFT" and self.shift_active)
            button.draw_background(overlay, is_active_toggle=is_toggle_on)
            
        # 2. Blend overlay with main frame (75% opacity) for glassmorphism effect
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
        
        # 3. Draw text and borders directly on frame for 100% sharpness and contrast
        for button in self.buttons + self.suggestion_buttons:
            is_toggle_on = (button.text == "CAPS" and self.caps_lock) or \
                           (button.text == "SHIFT" and self.shift_active)
            display_str = button.text if button.is_suggestion else self.get_display_char(button.text)
            button.draw_text_and_border(frame, display_text=display_str, is_active_toggle=is_toggle_on)

    def draw_text_display(self, frame):
        """Renders the top HUD display banner showing dynamically typed text."""
        x1, y1, x2, y2 = 60, 15, FRAME_WIDTH - 60, 95
        
        # Semi-transparent obsidian box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (25, 20, 15), cv2.FILLED)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 2)
        
        # HUD Header Label
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "DYNAMIC TEXT DISPLAY (Sent to active OS window via pynput):", 
                    (x1 + 15, y1 + 22), font, 0.45, (180, 210, 255), 1, cv2.LINE_AA)
        
        # Blinking cursor animation
        cursor = "|" if int(time.time() * 2) % 2 == 0 else " "
        display_string = self.typed_text + cursor
        
        # Dynamically truncate from left if text exceeds box width
        max_width = (x2 - x1) - 40
        while len(display_string) > 1 and cv2.getTextSize(display_string, font, 0.95, 2)[0][0] > max_width:
            display_string = "..." + display_string[4:]
            
        cv2.putText(frame, display_string, (x1 + 20, y1 + 62), font, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

    def draw_bottom_bar(self, frame):
        """Draws helper instructions and status footer."""
        y = FRAME_HEIGHT - 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        msg = f"PINCH Click | FIST: Clear | THUMBS UP: Enter | 'V' SIGN: Backspace | ROCK SIGN: Caps | F/ESC"
        
        # Dark footer bar
        cv2.rectangle(frame, (0, FRAME_HEIGHT - 35), (FRAME_WIDTH, FRAME_HEIGHT), (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, msg, (15, y), font, 0.44, (200, 200, 200), 1, cv2.LINE_AA)


def main():
    print("[INFO] Initializing AI Virtual Keyboard...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {CAMERA_INDEX}. Please verify your webcam connection.")
        return
        
    # Request HD resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    # Custom skeletal drawing specifications
    landmark_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
    connection_spec = mp_drawing.DrawingSpec(color=(180, 180, 180), thickness=2)
    
    vk = VirtualKeyboard()
    
    window_name = "AI Virtual Keyboard - DeepMind Edition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    is_fullscreen = True
    
    print("[INFO] Virtual Keyboard ready! Pinch Index & Middle finger tips together to type.")
    print("[INFO] Press 'f' to toggle Fullscreen | Press 'q' or ESC in the video window to exit.")
    
    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("[WARNING] Ignoring empty camera frame.")
                continue
                
            # Resize frame if camera doesn't natively support 1280x720
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                
            # Flip horizontally for intuitive mirror-like interaction
            frame = cv2.flip(frame, 1)
            
            # Reset hover states each frame before evaluation
            for button in vk.buttons + vk.suggestion_buttons:
                button.is_hovered = False
                
            # Convert BGR to RGB for MediaPipe processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)
            frame_rgb.flags.writeable = True
            
            # Process detected hands
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw skeletal hand landmarks
                    mp_drawing.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        mp_hands.HAND_CONNECTIONS,
                        landmark_spec,
                        connection_spec
                    )
                    # Evaluate hover and pinch interaction
                    vk.process_hand(frame, hand_landmarks)
            else:
                # If no hand detected, ensure click permission resets
                vk.can_click = True
                vk.active_button = None
                
            # Render Virtual Keyboard UI elements
            vk.draw_keyboard(frame)
            vk.draw_text_display(frame)
            vk.draw_bottom_bar(frame)
            
            # Display final composite frame in full screen / normal window
            cv2.imshow(window_name, frame)
            
            # Key listener for exit (ESC or 'q') and Fullscreen toggle ('f')
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord('f') or key == ord('F'):
                is_fullscreen = not is_fullscreen
                prop_val = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop_val)
                
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Virtual Keyboard terminated cleanly.")

if __name__ == "__main__":
    main()