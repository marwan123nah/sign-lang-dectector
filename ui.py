"""Desktop ASL alphabet recognizer with a sign-to-picture phrase panel."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from collections import Counter, deque
from hand_segmentation import extract_hand_roi
from landmarks import FEATURE_COUNT, LandmarkExtractor, detect_thumb_gesture
from prepare_hand_dataset import LANDMARK_SOURCE_ROOT
from text_builder import SpellingBuffer, apply_sign_to_text


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "landmark_model.keras"
CLASSES_PATH = ROOT / "models" / "labels.json"
SAMPLE_DIR = ROOT / "database" / "archive" / "asl_alphabet_test" / "asl_alphabet_test"
TRAINING_DATA_DIR = LANDMARK_SOURCE_ROOT
TRAINING_LOG_PATH = ROOT / "results" / "model_training.log"
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_FRAMES = 10
MIN_VOTE_RATIO = 0.50
GESTURE_HOLD_FRAMES = 4
GESTURE_RELEASE_FRAMES = 6


def _rounded_rgba(image_bgr: np.ndarray, radius: int = 10) -> np.ndarray:
    """Return a BGR image with antialiased, transparent rounded corners."""
    height, width = image_bgr.shape[:2]
    scale = 4
    radius = max(0, min(radius, width // 2, height // 2)) * scale
    mask = np.zeros((height * scale, width * scale), dtype=np.uint8)
    if radius == 0:
        mask.fill(255)
    else:
        scaled_width = width * scale
        scaled_height = height * scale
        cv2.rectangle(mask, (radius, 0), (scaled_width - radius - 1, scaled_height - 1), 255, -1)
        cv2.rectangle(mask, (0, radius), (scaled_width - 1, scaled_height - radius - 1), 255, -1)
        for center in (
            (radius, radius),
            (scaled_width - radius - 1, radius),
            (radius, scaled_height - radius - 1),
            (scaled_width - radius - 1, scaled_height - radius - 1),
        ):
            cv2.circle(mask, center, radius, 255, -1)
    alpha = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
    rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = alpha
    return rgba


class SignLanguageApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Signly · ASL Studio")
        self.root.geometry("1260x820")
        self.root.minsize(760, 560)
        self.dark = False
        self.colors: dict[str, str] = {}
        if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
            raise SystemExit("Landmark model is missing. Run prepare_hand_dataset.py and then model.py first.")
        self.model = tf.keras.models.load_model(MODEL_PATH)
        self.class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        if not isinstance(self.class_names, list) or not all(isinstance(name, str) for name in self.class_names):
            raise ValueError("labels.json must contain an ordered list of label strings")
        if self.model.input_shape[-1] != FEATURE_COUNT:
            raise ValueError(f"Expected a landmark model with {FEATURE_COUNT} input features")
        if self.model.output_shape[-1] != len(self.class_names):
            raise ValueError("Model output count does not match labels.json")

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise SystemExit("Cannot access the camera. Check camera permissions and try again.")
        # Request a sharper feed; camera drivers may choose a supported mode.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.extractor = LandmarkExtractor(static_image_mode=False)
        self.buffer = SpellingBuffer()
        self.recent: deque[tuple[str, float]] = deque(maxlen=SMOOTHING_FRAMES)
        self.no_hand_frames = 0
        self.gesture_candidate: str | None = None
        self.gesture_candidate_frames = 0
        self.gesture_latched: str | None = None
        self.gesture_release_frames = 0
        self.camera_mirrored = True
        self.prediction = "Waiting for a hand"
        self.confidence = 0.0
        self.preview_image: tk.PhotoImage | None = None
        self.latest_features: np.ndarray | None = None
        self.latest_hand_landmarks = None
        self.latest_frame: np.ndarray | None = None
        self.training_process: subprocess.Popen | None = None
        self.training_run_id = 0
        self.training_rerun_requested = False
        self.training_lock = threading.Lock()
        self.pending_sample_saves = 0
        self.reloading_model = False
        self.closing = False
        self.sample_images: dict[str, tk.PhotoImage] = {}
        self.chat_bubbles: list[tk.Label] = []
        self._build_ui()
        self._apply_theme()
        self.compact_layout: bool | None = None
        self.root.bind("<Configure>", self._on_window_resize)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after_idle(lambda: self._apply_responsive_layout(self.root.winfo_width()))
        self.root.after(33, self._update_camera)

    def _build_ui(self) -> None:
        self.style = ttk.Style(self.root)
        self.style.theme_use("clam")
        self.root.columnconfigure(0, weight=6)
        self.root.columnconfigure(1, weight=5)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(24, 18, 24, 12))
        self.header = header
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.columnconfigure(0, weight=1)
        title_box = ttk.Frame(header)
        title_box.grid(row=0, column=0, sticky="w")
        ttk.Label(title_box, text="Signly", style="Title.TLabel").pack(side="left")
        self.subtitle_label = ttk.Label(title_box, text="  ASL alphabet studio", style="Subtitle.TLabel")
        self.subtitle_label.pack(side="left", padx=(8, 0), pady=(7, 0))
        self.theme_button = ttk.Button(header, text="☾  Dark mode", command=self.toggle_theme, style="Soft.TButton")
        self.theme_button.grid(row=0, column=1, sticky="e")

        self.left = ttk.Frame(self.root, padding=(24, 8, 12, 22))
        self.left.grid(row=1, column=0, sticky="nsew")
        # Give the camera preview the flexible height; controls should keep
        # their natural size below it instead of consuming the spare space.
        self.left.rowconfigure(0, weight=1)
        self.left.rowconfigure(1, weight=0)
        self.left.columnconfigure(0, weight=1)
        self.right = ttk.Frame(self.root, padding=(12, 8, 24, 22))
        self.right.grid(row=1, column=1, sticky="nsew")
        self.right.rowconfigure(1, weight=1)
        self.right.columnconfigure(0, weight=1)

        self.camera_card = ttk.Frame(self.left, style="Card.TFrame", padding=14)
        self.camera_card.grid(row=0, column=0, sticky="nsew")
        self.camera_card.columnconfigure(0, weight=1)
        cam_heading = ttk.Frame(self.camera_card, style="Card.TFrame")
        cam_heading.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(cam_heading, text="Live camera", style="CardTitle.TLabel").pack(side="left")
        self.live_badge = ttk.Label(cam_heading, text="● LIVE", style="Badge.TLabel")
        self.live_badge.pack(side="right")
        self.video_label = ttk.Label(self.camera_card, style="Video.TLabel", anchor="center")
        self.video_label.grid(row=1, column=0, sticky="nsew")
        self.camera_card.rowconfigure(1, weight=1)

        self.controls = ttk.Frame(self.left, style="Card.TFrame", padding=16)
        self.controls.grid(row=1, column=0, sticky="new", pady=(14, 0))
        self.controls.columnconfigure(0, weight=1)
        status_row = ttk.Frame(self.controls, style="Card.TFrame")
        status_row.grid(row=0, column=0, sticky="ew")
        status_row.columnconfigure(0, weight=1)
        self.prediction_label = ttk.Label(status_row, text="Prediction: —", style="CardTitle.TLabel")
        self.prediction_label.grid(row=0, column=0, sticky="w")
        self.confidence_label = ttk.Label(status_row, text="Confidence  —", style="Confidence.TLabel")
        self.confidence_label.grid(row=0, column=1, sticky="e")
        self.progress = ttk.Progressbar(self.controls, maximum=100, mode="determinate", style="Confidence.Horizontal.TProgressbar")
        self.progress.grid(row=1, column=0, sticky="ew", pady=(9, 15))
        self.pending_label = ttk.Label(self.controls, text="Hold a sign steady to make a prediction.", style="Hint.TLabel")
        self.pending_label.grid(row=2, column=0, sticky="w", pady=(0, 12))
        button_row = ttk.Frame(self.controls, style="Card.TFrame")
        button_row.grid(row=3, column=0, sticky="ew")
        for col in range(5):
            button_row.columnconfigure(col, weight=1)
        self.control_buttons = [
            ttk.Button(button_row, text="👍  Confirm", command=self.confirm, style="Accent.TButton"),
            ttk.Button(button_row, text="👎  Deny", command=self.reject, style="Soft.TButton"),
            ttk.Button(button_row, text="⌫  Delete letter", command=self.delete_letter, style="Soft.TButton"),
            ttk.Button(button_row, text="⌫  Delete word", command=self.delete_word, style="Soft.TButton"),
            ttk.Button(button_row, text="Clear", command=self.clear_text, style="Soft.TButton"),
        ]
        self._layout_control_buttons(compact=False)
        ttk.Label(self.controls, text="Sentence", style="Hint.TLabel").grid(row=4, column=0, sticky="w", pady=(16, 4))
        self.sentence_label = ttk.Label(self.controls, text="", style="Sentence.TLabel", anchor="w")
        self.sentence_label.grid(row=5, column=0, sticky="ew")
        self.learn_button = ttk.Button(
            self.controls,
            text="⚑  Wrong letter? Add sample",
            command=self.add_corrected_sample,
            style="Soft.TButton",
        )
        self.learn_button.grid(row=6, column=0, sticky="ew", pady=(12, 0))

        chat_head = ttk.Frame(self.right, style="Card.TFrame", padding=(18, 16))
        chat_head.grid(row=0, column=0, sticky="ew")
        chat_head.columnconfigure(0, weight=1)
        ttk.Label(chat_head, text="Sign it", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(chat_head, text="Type a word to see it fingerspelled", style="Hint.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 0))
        chat_card = ttk.Frame(self.right, style="Card.TFrame", padding=(10, 8))
        chat_card.grid(row=1, column=0, sticky="nsew", pady=(10, 10))
        chat_card.rowconfigure(0, weight=1)
        chat_card.columnconfigure(0, weight=1)
        self.chat_canvas = tk.Canvas(chat_card, highlightthickness=0, bd=0)
        self.chat_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(chat_card, orient="vertical", command=self.chat_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.chat_canvas.configure(yscrollcommand=scrollbar.set)
        self.chat_inner = ttk.Frame(self.chat_canvas, padding=8)
        self.chat_window = self.chat_canvas.create_window((0, 0), window=self.chat_inner, anchor="nw")
        self.chat_inner.bind("<Configure>", self._update_chat_scroll)
        self.chat_canvas.bind("<Configure>", self._resize_chat_inner)
        self._add_welcome()

        compose = ttk.Frame(self.right, style="Card.TFrame", padding=10)
        compose.grid(row=2, column=0, sticky="ew")
        compose.columnconfigure(0, weight=1)
        self.entry = ttk.Entry(compose, font=("Segoe UI", 11))
        self.entry.grid(row=0, column=0, sticky="ew", ipady=8, padx=(0, 8))
        self.entry.insert(0, "Type a word…")
        self.entry.bind("<FocusIn>", self._clear_placeholder)
        self.entry.bind("<Return>", self.send_message)
        ttk.Button(compose, text="Send  ➤", command=self.send_message, style="Accent.TButton").grid(row=0, column=1)

    def _on_window_resize(self, event: tk.Event) -> None:
        if event.widget is self.root and event.width > 1:
            self._apply_responsive_layout(event.width)

    def _apply_responsive_layout(self, width: int) -> None:
        compact = width < 920
        if compact != self.compact_layout:
            self.compact_layout = compact
            if compact:
                self.left.configure(padding=(16, 8, 8, 14))
                self.right.configure(padding=(8, 8, 16, 14))
                self.header_padding = (16, 12, 16, 8)
                self.camera_card.configure(padding=10)
                self.controls.configure(padding=11)
                self.subtitle_label.pack_forget()
            else:
                self.left.configure(padding=(24, 8, 12, 22))
                self.right.configure(padding=(12, 8, 24, 22))
                self.header_padding = (24, 18, 24, 12)
                self.camera_card.configure(padding=14)
                self.controls.configure(padding=16)
                self.subtitle_label.pack(side="left", padx=(8, 0), pady=(7, 0))
            self._layout_control_buttons(compact)
            self.header.configure(padding=self.header_padding)

        left_width = max(180, self.left.winfo_width() - 48)
        self.pending_label.configure(wraplength=left_width)
        self.sentence_label.configure(wraplength=left_width)
        bubble_width = max(140, self.chat_canvas.winfo_width() - 70)
        for bubble in self.chat_bubbles:
            bubble.configure(wraplength=bubble_width)

    def _layout_control_buttons(self, compact: bool) -> None:
        for button in self.control_buttons:
            button.grid_forget()
        button_row = self.control_buttons[0].master
        for col in range(len(self.control_buttons)):
            button_row.columnconfigure(col, weight=0)
        if compact:
            for col in range(2):
                button_row.columnconfigure(col, weight=1)
            placements = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0))
            for button, (row, col) in zip(self.control_buttons, placements):
                button.grid(row=row, column=col, sticky="ew", padx=4, pady=4)
        else:
            for col in range(len(self.control_buttons)):
                button_row.columnconfigure(col, weight=1)
            for col, button in enumerate(self.control_buttons):
                button.grid(row=0, column=col, sticky="ew", padx=4, pady=3)

    def _apply_theme(self) -> None:
        if self.dark:
            c = {"bg": "#171923", "card": "#222532", "card2": "#292d3c", "fg": "#f1f2f8", "muted": "#a4a9ba", "accent": "#8f86ff", "accent_hover": "#a29bff", "line": "#35394b", "video": "#101219"}
        else:
            c = {"bg": "#f2f4f9", "card": "#ffffff", "card2": "#f6f7fc", "fg": "#25283a", "muted": "#777d91", "accent": "#6658e8", "accent_hover": "#5648d4", "line": "#e5e8f0", "video": "#e8eaf1"}
        self.colors = c
        self.root.configure(bg=c["bg"])
        self.style.configure("TFrame", background=c["bg"])
        self.style.configure("Card.TFrame", background=c["card"], relief="flat")
        self.style.configure("Title.TLabel", background=c["bg"], foreground=c["fg"], font=("Segoe UI", 23, "bold"))
        self.style.configure("Subtitle.TLabel", background=c["bg"], foreground=c["muted"], font=("Segoe UI", 10))
        self.style.configure("CardTitle.TLabel", background=c["card"], foreground=c["fg"], font=("Segoe UI", 13, "bold"))
        self.style.configure("Hint.TLabel", background=c["card"], foreground=c["muted"], font=("Segoe UI", 9))
        self.style.configure("Badge.TLabel", background=c["card2"], foreground=c["accent"], font=("Segoe UI", 9, "bold"), padding=(9, 4))
        self.style.configure("Confidence.TLabel", background=c["card"], foreground=c["accent"], font=("Segoe UI", 10, "bold"))
        self.style.configure("Sentence.TLabel", background=c["card2"], foreground=c["fg"], font=("Segoe UI", 12), padding=(10, 9))
        self.style.configure("Video.TLabel", background=c["video"], foreground=c["muted"])
        self.style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(10, 9), borderwidth=0, relief="flat")
        self.style.configure("Accent.TButton", background=c["accent"], foreground="#ffffff")
        self.style.map("Accent.TButton", background=[("active", c["accent_hover"])])
        self.style.configure("Soft.TButton", background=c["card2"], foreground=c["fg"])
        self.style.map("Soft.TButton", background=[("active", c["line"])])
        self.style.configure("Confidence.Horizontal.TProgressbar", troughcolor=c["card2"], background=c["accent"], bordercolor=c["card"])
        self.chat_canvas.configure(bg=c["card"])
        for widget in getattr(self, "chat_inner", ()).winfo_children() if hasattr(self, "chat_inner") else ():
            self._theme_chat_widget(widget)
        if hasattr(self, "theme_button"):
            self.theme_button.configure(text="☀  Light mode" if self.dark else "☾  Dark mode")

    def _theme_chat_widget(self, widget: tk.Widget) -> None:
        try:
            widget.configure(bg=self.colors["card2"], fg=self.colors["fg"])
        except tk.TclError:
            pass
        for child in widget.winfo_children():
            self._theme_chat_widget(child)

    def toggle_theme(self) -> None:
        self.dark = not self.dark
        self._apply_theme()

    def _clear_placeholder(self, _event: tk.Event) -> None:
        if self.entry.get() == "Type a word…":
            self.entry.delete(0, tk.END)

    def _update_chat_scroll(self, _event: tk.Event | None = None) -> None:
        self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox("all"))
        self.chat_canvas.yview_moveto(1)

    def _resize_chat_inner(self, event: tk.Event) -> None:
        self.chat_canvas.itemconfigure(self.chat_window, width=event.width)
        bubble_width = max(140, event.width - 70)
        for bubble in self.chat_bubbles:
            bubble.configure(wraplength=bubble_width)

    def _add_welcome(self) -> None:
        tk.Label(self.chat_inner, text="Write a word and its ASL letter signs will appear here.", wraplength=330, justify="left", padx=14, pady=12, bg=self.colors.get("card2", "#f6f7fc"), fg=self.colors.get("muted", "#777d91"), font=("Segoe UI", 10)).pack(fill="x", pady=8)

    def send_message(self, _event: tk.Event | None = None) -> None:
        text = self.entry.get().strip()
        if not text or text == "Type a word…":
            return
        self.entry.delete(0, tk.END)
        bubble_width = max(140, self.chat_canvas.winfo_width() - 70)
        bubble = tk.Label(self.chat_inner, text=text, justify="left", anchor="w", padx=13, pady=10, bg=self.colors["accent"], fg="#ffffff", font=("Segoe UI", 11, "bold"), wraplength=bubble_width)
        bubble.pack(anchor="e", fill="x", padx=(28, 3), pady=(10, 5))
        self.chat_bubbles.append(bubble)
        signs = ttk.Frame(self.chat_inner, style="Card.TFrame", padding=8)
        signs.pack(anchor="w", fill="x", padx=(3, 18), pady=(0, 10))
        self._render_signs(signs, text.upper())
        self._update_chat_scroll()

    def _render_signs(self, parent: ttk.Frame, text: str) -> None:
        # Keep each word separate and lay its letters out in reading order.
        max_columns = 3
        words = text.split()
        for word_index, word in enumerate(words, start=1):
            word_frame = ttk.Frame(parent, style="Card.TFrame")
            word_frame.pack(fill="x", pady=(0, 8))
            ttk.Label(
                word_frame,
                text=f"Word {word_index}: {word}",
                style="Hint.TLabel",
            ).grid(row=0, column=0, columnspan=max_columns, sticky="w", padx=3, pady=(2, 3))

            letter_index = 0
            for char in word:
                if not char.isalpha() or not char.isascii():
                    continue
                card = ttk.Frame(word_frame, style="Card.TFrame", padding=3)
                card.grid(
                    row=1 + letter_index // max_columns,
                    column=letter_index % max_columns,
                    padx=2,
                    pady=2,
                    sticky="n",
                )
                # J and Z use motion in ASL; their reference cards are a
                # still-pose guide, as they were in the original layout.
                image = self._get_sign_image(char)
                if image:
                    tk.Label(card, image=image, bg=self.colors["card2"], bd=0).pack()
                else:
                    tk.Label(card, text="?", width=7, height=4, bg=self.colors["card2"], fg=self.colors["muted"]).pack()
                ttk.Label(card, text=char, style="Hint.TLabel", anchor="center").pack(fill="x", pady=(3, 0))
                letter_index += 1

            if word_index < len(words):
                space_card = ttk.Frame(parent, style="Card.TFrame", padding=3)
                space_card.pack(anchor="w", pady=(0, 8))
                space_image = self._get_sign_image("space")
                if space_image:
                    tk.Label(space_card, image=space_image, bg=self.colors["card2"], bd=0).pack()
                else:
                    tk.Label(space_card, text="␠", width=7, height=4, bg=self.colors["card2"], fg=self.colors["muted"], font=("Segoe UI", 18)).pack()
                ttk.Label(space_card, text="SPACE", style="Hint.TLabel", anchor="center").pack(fill="x", pady=(3, 0))

    def _get_sign_image(self, letter: str) -> tk.PhotoImage | None:
        if letter in self.sample_images:
            return self.sample_images[letter]
        path = SAMPLE_DIR / f"{letter}_test.jpg"
        if not path.exists():
            return None
        image = cv2.imread(str(path))
        if image is None:
            return None
        image = cv2.resize(image, (74, 74), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", _rounded_rgba(image))
        if not ok:
            return None
        data = base64.b64encode(encoded.tobytes()).decode("ascii")
        photo = tk.PhotoImage(data=data)
        self.sample_images[letter] = photo
        return photo

    def _update_camera(self) -> None:
        ok, frame = self.cap.read()
        if ok:
            self.latest_frame = frame
            display = frame.copy()
            hands = self.extractor.process_all(frame)
            for _features, landmarks in hands:
                mp.solutions.drawing_utils.draw_landmarks(
                    display, landmarks, mp.solutions.hands.HAND_CONNECTIONS
                )

            gesture_index = None
            gesture = None
            if len(hands) >= 2:
                for hand_index, (_hand_features, hand_landmarks) in enumerate(hands):
                    gesture = detect_thumb_gesture(hand_landmarks)
                    if gesture is not None:
                        gesture_index = hand_index
                        break
            self._update_confirmation_gesture(gesture)

            sign_hand = next(
                (hand for index, hand in enumerate(hands) if index != gesture_index),
                None,
            )
            if sign_hand is not None:
                features, sign_landmarks = sign_hand
                self.no_hand_frames = 0
                self.latest_features = features
                self.latest_hand_landmarks = sign_landmarks
                if features is None:
                    self.recent.clear()
                    self._lost_hand()
                elif self.reloading_model:
                    self.prediction = "Loading updated model…"
                else:
                    model_input = np.asarray(features, dtype=np.float32).reshape(1, FEATURE_COUNT)
                    scores = self.model(model_input, training=False).numpy()[0]
                    index = int(np.argmax(scores))
                    self.recent.append((self.class_names[index], float(scores[index])))
                    winner, votes = Counter(label for label, _ in self.recent).most_common(1)[0]
                    self.confidence = float(np.mean([
                        score for label, score in self.recent if label == winner
                    ]))
                    enough_votes = (
                        len(self.recent) == SMOOTHING_FRAMES
                        and votes > len(self.recent) * MIN_VOTE_RATIO
                    )
                    if enough_votes and self.confidence >= CONFIDENCE_THRESHOLD:
                        self.prediction = winner
                        self.buffer.propose(winner)
                    else:
                        self.prediction = "?"
            else:
                self.recent.clear()
                self.latest_features = None
                self.latest_hand_landmarks = None
                self._lost_hand()
            if self.camera_mirrored:
                display = cv2.flip(display, 1)
            display = self._fit_camera_frame(display)
            ok, encoded = cv2.imencode(".png", display, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                self.preview_image = tk.PhotoImage(data=base64.b64encode(encoded).decode("ascii"))
                self.video_label.configure(image=self.preview_image, text="")
            self._refresh_status()
        else:
            self.latest_frame = None
            self.latest_features = None
            self.latest_hand_landmarks = None
            self.recent.clear()
            self._lost_hand()
            self.prediction = "Camera unavailable"
            self._refresh_status()
        self.root.after(33, self._update_camera)

    def _update_confirmation_gesture(self, gesture: str | None) -> None:
        """Apply one confirmation per held thumb pose, then wait for release."""
        if gesture is None:
            self.gesture_candidate = None
            self.gesture_candidate_frames = 0
            if self.gesture_latched is not None:
                self.gesture_release_frames += 1
                if self.gesture_release_frames >= GESTURE_RELEASE_FRAMES:
                    self.gesture_latched = None
                    self.gesture_release_frames = 0
            return

        self.gesture_release_frames = 0
        if gesture == self.gesture_latched:
            return
        if gesture == self.gesture_candidate:
            self.gesture_candidate_frames += 1
        else:
            self.gesture_candidate = gesture
            self.gesture_candidate_frames = 1

        if self.gesture_candidate_frames >= GESTURE_HOLD_FRAMES:
            if gesture == "up":
                self.confirm()
            else:
                self.reject()
            self.gesture_latched = gesture
            self.gesture_candidate = None
            self.gesture_candidate_frames = 0

    def _fit_camera_frame(self, frame: np.ndarray) -> np.ndarray:
        """Fill the current preview dimensions while preserving image proportions."""
        target_w = max(1, self.video_label.winfo_width())
        target_h = max(1, self.video_label.winfo_height())
        frame_h, frame_w = frame.shape[:2]
        target_ratio = target_w / target_h
        frame_ratio = frame_w / frame_h

        # Center-crop whichever dimension exceeds the live panel's aspect
        # ratio, then resize to the exact panel size without stretching.
        if frame_ratio > target_ratio:
            crop_w = max(1, min(frame_w, round(frame_h * target_ratio)))
            left = (frame_w - crop_w) // 2
            frame = frame[:, left:left + crop_w]
        else:
            crop_h = max(1, min(frame_h, round(frame_w / target_ratio)))
            top = (frame_h - crop_h) // 2
            frame = frame[top:top + crop_h, :]

        crop_h, crop_w = frame.shape[:2]
        scale = min(target_w / crop_w, target_h / crop_h)
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        return cv2.resize(frame, (target_w, target_h), interpolation=interpolation)

    def _lost_hand(self) -> None:
        self.no_hand_frames += 1
        self.prediction = "Waiting for a hand"
        self.confidence = 0.0
        if self.no_hand_frames >= 6:
            self.buffer.rearm()

    def _refresh_status(self) -> None:
        self.prediction_label.configure(text=f"Prediction: {self.prediction}")
        self.confidence_label.configure(text=f"Confidence  {self.confidence * 100:.1f}%" if self.confidence else "Confidence  —")
        self.progress["value"] = self.confidence * 100
        self.sentence_label.configure(text=self.buffer.text or "Your sentence will appear here")
        if self.buffer.pending_sign:
            self.pending_label.configure(
                text=f"Add “{self.buffer.pending_sign}”? Thumbs up confirms; thumbs down denies with your other hand."
            )
        elif self.prediction == "?":
            self.pending_label.configure(text="Low or changing confidence · hold the sign steady")
        elif self.training_process is not None and self.training_process.poll() is None:
            self.pending_label.configure(text="Training on your labeled examples in the background…")
        elif self.pending_sample_saves:
            self.pending_label.configure(text="Saving your example and starting training in the background…")
        elif self.reloading_model:
            self.pending_label.configure(text="Training finished · loading the updated active model…")
        else:
            self.pending_label.configure(text="Hold a letter sign; use your other hand for thumbs up or down.")

    def confirm(self) -> None:
        self.buffer.confirm_pending()
        self._refresh_status()

    def reject(self) -> None:
        self.buffer.reject_pending()
        self._refresh_status()

    def delete_letter(self) -> None:
        self.buffer.text = apply_sign_to_text(self.buffer.text, "del")
        self._refresh_status()

    def delete_word(self) -> None:
        self.buffer.text = self.buffer.text.rstrip()
        self.buffer.text = self.buffer.text.rsplit(" ", 1)[0] if " " in self.buffer.text else ""
        self._refresh_status()

    def clear_text(self) -> None:
        self.buffer.clear()
        self._refresh_status()

    def add_corrected_sample(self) -> None:
        if (
            self.latest_features is None
            or self.latest_frame is None
            or self.latest_hand_landmarks is None
        ):
            messagebox.showinfo("No hand in view", "Show a hand sign to the camera before correcting a prediction.", parent=self.root)
            return
        snapshot = self.latest_frame.copy()
        hand_points = [
            (point.x, point.y)
            for point in self.latest_hand_landmarks.landmark
        ]
        hand_roi = extract_hand_roi(snapshot, hand_points)
        if hand_roi is None:
            messagebox.showerror(
                "Could not capture the sign",
                "The selected hand could not be isolated from the camera frame. Try again.",
                parent=self.root,
            )
            return
        snapshot, _bounds = hand_roi
        popup = tk.Toplevel(self.root)
        popup.title("Add a sign example")
        popup.transient(self.root)
        popup.resizable(False, False)
        popup.grab_set()

        panel = ttk.Frame(popup, padding=20)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Add a corrected example", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(panel, text="Check the captured sign, then choose its correct label.", style="Hint.TLabel").pack(anchor="w", pady=(5, 12))

        image = self._photo_for_crop(snapshot, 300, 240)
        preview = ttk.Label(panel, image=image, anchor="center")
        preview.image = image
        preview.pack(pady=(0, 14))
        ttk.Label(panel, text="What is this sign?", style="Hint.TLabel").pack(anchor="w")
        label_var = tk.StringVar(value="")
        choices = [name for name in self.class_names if name != "nothing"]
        choices = sorted(choices, key=lambda name: (name in {"del", "space"}, name))
        label_picker = ttk.Combobox(panel, textvariable=label_var, values=choices, state="readonly", font=("Segoe UI", 11))
        label_picker.pack(fill="x", pady=(5, 14))
        label_picker.focus_set()

        actions = ttk.Frame(panel)
        actions.pack(fill="x")
        ttk.Button(actions, text="Cancel", command=popup.destroy, style="Soft.TButton").pack(side="right", padx=(8, 0))
        ttk.Button(
            actions,
            text="Add sample & train",
            command=lambda: self._save_correction_sample(popup, label_var.get(), snapshot),
            style="Accent.TButton",
        ).pack(side="right")

    def _photo_for_crop(self, frame: np.ndarray, max_width: int, max_height: int) -> tk.PhotoImage:
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        ok, encoded = cv2.imencode(".png", _rounded_rgba(resized, radius=14))
        if not ok:
            raise OSError("Could not prepare the captured sign preview.")
        return tk.PhotoImage(data=base64.b64encode(encoded).decode("ascii"))

    def _save_correction_sample(self, popup: tk.Toplevel, label: str, snapshot: np.ndarray) -> None:
        if label not in self.class_names or label == "nothing":
            messagebox.showerror("Choose a label", "Select the correct sign label before adding the example.", parent=popup)
            return
        target_dir = TRAINING_DATA_DIR / label
        if not target_dir.is_dir():
            messagebox.showerror("Dataset class not found", f"The training data folder for “{label}” is missing:\n{target_dir}", parent=popup)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
        sample_path = target_dir / f"camera_{stamp}.jpg"
        popup.destroy()
        self.recent.clear()
        self.pending_sample_saves += 1
        self.pending_label.configure(text="Saving your example and starting training in the background…")
        threading.Thread(
            target=self._save_example_and_start_training,
            args=(label, sample_path, snapshot),
            daemon=True,
        ).start()

    def _save_example_and_start_training(self, label: str, sample_path: Path, snapshot: np.ndarray) -> None:
        try:
            if not cv2.imwrite(str(sample_path), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise OSError("The captured example could not be added to the dataset.")
            queued = self._start_model_training()
            error = None
        except Exception as exc:
            queued = False
            error = str(exc)
        if self.closing:
            return
        try:
            self.root.after(0, self._sample_saved_and_training_started, label, sample_path, queued, error)
        except tk.TclError:
            pass

    def _sample_saved_and_training_started(
        self,
        label: str,
        sample_path: Path,
        queued: bool,
        error: str | None,
    ) -> None:
        self.pending_sample_saves = max(0, self.pending_sample_saves - 1)
        if error:
            messagebox.showerror(
                "Example saved, training unavailable" if sample_path.exists() else "Could not save example",
                (
                    f"The image is saved, but model.py could not be started.\n{error}"
                    if sample_path.exists()
                    else error
                ),
                parent=self.root,
            )
            return
        if queued:
            message = f"Saved this {label} example. Training is active; another run is queued to include this image."
        else:
            message = f"Saved this {label} example. Training has started in the background."
        messagebox.showinfo("Example added", message, parent=self.root)

    def _start_model_training(self) -> bool:
        """Start model.py without blocking the UI; return if another run is active."""
        with self.training_lock:
            if self.training_process is not None and self.training_process.poll() is None:
                self.training_rerun_requested = True
                return True

            ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
            # Keep this log focused on the active training run so an old
            # traceback cannot be mistaken for the result of a new run.
            log_file = open(TRAINING_LOG_PATH, "w", encoding="utf-8", buffering=1)
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self.training_process = subprocess.Popen(
                    [sys.executable, str(ROOT / "model.py")],
                    cwd=ROOT,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creation_flags,
                )
            except Exception:
                log_file.close()
                raise
            log_file.close()
            self.training_run_id += 1
            run_id = self.training_run_id

        if not self.closing:
            try:
                self.root.after(0, self._training_started, run_id)
            except tk.TclError:
                pass
        return False

    def _training_started(self, run_id: int) -> None:
        if self.closing or run_id != self.training_run_id:
            return
        self.pending_label.configure(text="Training on your labeled examples in the background…")
        self.root.after(1000, self._poll_model_training, run_id)

    def _poll_model_training(self, run_id: int) -> None:
        if self.closing or run_id != self.training_run_id:
            return
        with self.training_lock:
            process = self.training_process
            if process is None:
                return
            exit_code = process.poll()
            if exit_code is None:
                self.root.after(1000, self._poll_model_training, run_id)
                return
            self.training_process = None
            rerun = self.training_rerun_requested and exit_code == 0
            self.training_rerun_requested = False

        if exit_code != 0:
            self.pending_label.configure(text="Training failed · see results/model_training.log")
            messagebox.showerror(
                "Training failed",
                f"model.py exited with code {exit_code}. The image is saved; see the training log for details:\n{TRAINING_LOG_PATH}",
                parent=self.root,
            )
            return

        if rerun:
            self._start_model_training()
            return

        self.reloading_model = True
        self.pending_label.configure(text="Training finished · loading the updated active model…")
        threading.Thread(target=self._load_active_model, daemon=True).start()

    def _load_active_model(self) -> None:
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
            if not isinstance(class_names, list) or not class_names or not all(isinstance(name, str) for name in class_names):
                raise ValueError("labels.json must contain an ordered list of label strings")
            if model.input_shape[-1] != FEATURE_COUNT:
                raise ValueError(f"Expected a landmark model with {FEATURE_COUNT} input features")
            if model.output_shape[-1] != len(class_names):
                raise ValueError("Model output count does not match labels.json")
            error = None
        except Exception as exc:
            model = None
            class_names = None
            error = str(exc)
        if self.closing:
            return
        try:
            self.root.after(0, self._active_model_loaded, model, class_names, error)
        except tk.TclError:
            pass

    def _active_model_loaded(self, model, class_names, error: str | None) -> None:
        self.reloading_model = False
        if error:
            self.pending_label.configure(text="Training completed · model reload failed; restart the app")
            messagebox.showerror("Model reload failed", f"Training ended, but the active model could not be reloaded:\n{error}", parent=self.root)
            return
        self.model = model
        self.class_names = class_names
        self.recent.clear()
        self.prediction = "Updated model ready"
        self._refresh_status()
        messagebox.showinfo(
            "Training complete",
            "Training finished. If the validation results improved, the new model is now active; otherwise the better existing model was kept.",
            parent=self.root,
        )

    def close(self) -> None:
        self.closing = True
        self.cap.release()
        self.extractor.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SignLanguageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
