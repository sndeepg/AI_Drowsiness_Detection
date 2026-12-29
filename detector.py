import cv2
import time
import math
import numpy as np
import mediapipe as mp
import os
import tensorflow as tf

from config import *


class DrowsinessDetector:

    def __init__(self):

        # =====================================================
        # MEDIAPIPE FACE MESH
        # =====================================================

        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # =====================================================
        # STATE VARIABLES
        # =====================================================

        self.closed_since = None
        self.last_center = None

        self.started = time.time()

        self.baseline = []
        self.base = None
        self.calibrated = False

        # =====================================================
        # CNN DROWSINESS MODEL
        # =====================================================

        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models",
            "drowsiness_cnn.keras"
        )

        self.cnn_model = None
        self.cnn_status = "UNKNOWN"
        self.cnn_drowsy_probability = 0.0
        self.cnn_counter = 0

        if os.path.exists(model_path):
            try:
                self.cnn_model = tf.keras.models.load_model(
                    model_path
                )
                self.cnn_status = "READY"
                print("CNN model loaded successfully.")
            except Exception as e:
                print("CNN model loading failed:", e)
        else:
            print("CNN model not found:", model_path)

        # Smooth EAR to reduce sudden fluctuations
        self.ear_history = []

        # =====================================================
        # MEDIAPIPE LANDMARK INDEXES
        # =====================================================

        # Left eye
        self.LEFT_EYE = [
            33,    # outer
            160,   # upper
            158,   # upper
            133,   # inner
            153,   # lower
            144    # lower
        ]

        # Right eye
        self.RIGHT_EYE = [
            362,   # outer
            385,   # upper
            387,   # upper
            263,   # inner
            373,   # lower
            380    # lower
        ]

        # Mouth landmarks
        self.MOUTH_TOP = 13
        self.MOUTH_BOTTOM = 14
        self.MOUTH_LEFT = 78
        self.MOUTH_RIGHT = 308

    # =========================================================
    # DEFAULT RESULT
    # =========================================================

    def empty(self):

        return {
            "face_detected": False,
            "eye_status": "UNKNOWN",
            "mouth_status": "UNKNOWN",
            "head_status": "UNKNOWN",

            "ear": 0.30,
            "mar": 0.30,

            "head_movement": 0,

            "fatigue_score": 0,

            "risk": "LOW",

            "alert": "NORMAL",

            "apfi": 0,

            "calibration": "CALIBRATING",

            "cnn_status": "UNKNOWN",

            "cnn_drowsy_probability": 0.0
        }

    # =========================================================
    # CNN DROWSINESS PREDICTION
    # =========================================================

    def cnn_predict(self, face_roi):

        if self.cnn_model is None:
            return "UNKNOWN", 0.0

        if face_roi is None or face_roi.size == 0:
            return "UNKNOWN", 0.0

        try:
            image = cv2.resize(
                face_roi,
                (128, 128)
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            image = image.astype(np.float32)

            # Do NOT divide by 255 here.
            # The trained CNN already contains Rescaling(1/255).

            image = np.expand_dims(
                image,
                axis=0
            )

            prediction = float(
                self.cnn_model.predict(
                    image,
                    verbose=0
                )[0][0]
            )

            # Training folders are alphabetically ordered:
            # drowsy = class 0
            # non_drowsy = class 1
            if prediction >= 0.5:
                label = "NON-DROWSY"
                drowsy_probability = 1.0 - prediction
            else:
                label = "DROWSY"
                drowsy_probability = prediction

            return label, float(drowsy_probability)

        except Exception as e:
            print("CNN prediction error:", e)
            return "UNKNOWN", 0.0

    # =========================================================
    # DISTANCE
    # =========================================================

    def distance(self, p1, p2):

        return math.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2
        )

    # =========================================================
    # EAR - EYE ASPECT RATIO
    # =========================================================

    def calculate_ear(self, points, landmarks):

        try:

            p1 = landmarks[points[0]]
            p2 = landmarks[points[1]]
            p3 = landmarks[points[2]]
            p4 = landmarks[points[3]]
            p5 = landmarks[points[4]]
            p6 = landmarks[points[5]]

            vertical_1 = self.distance(p2, p6)
            vertical_2 = self.distance(p3, p5)

            horizontal = self.distance(p1, p4)

            if horizontal == 0:
                return 0.30

            ear = (
                vertical_1 + vertical_2
            ) / (
                2.0 * horizontal
            )

            return float(ear)

        except Exception:

            return 0.30

    # =========================================================
    # MAR - MOUTH ASPECT RATIO
    # =========================================================

    def calculate_mar(self, landmarks):

        try:

            top = landmarks[self.MOUTH_TOP]
            bottom = landmarks[self.MOUTH_BOTTOM]

            left = landmarks[self.MOUTH_LEFT]
            right = landmarks[self.MOUTH_RIGHT]

            vertical = self.distance(
                top,
                bottom
            )

            horizontal = self.distance(
                left,
                right
            )

            if horizontal == 0:
                return 0.30

            mar = vertical / horizontal

            return float(mar)

        except Exception:

            return 0.30

    # =========================================================
    # MAIN PROCESS
    # =========================================================

    def process(self, frame):

        result = self.empty()

        if frame is None or frame.size == 0:

            return frame, result

        # -----------------------------------------------------
        # Resize
        # -----------------------------------------------------

        original_height, original_width = frame.shape[:2]

        scale = 1.0

        if original_width > 900:

            scale = 900 / original_width

            small = cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale
            )

        else:

            small = frame.copy()

        # -----------------------------------------------------
        # RGB conversion
        # -----------------------------------------------------

        rgb = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2RGB
        )

        # -----------------------------------------------------
        # FACE MESH
        # -----------------------------------------------------

        output = self.face_mesh.process(rgb)

        if not output.multi_face_landmarks:

            return frame, result

        face_landmarks = output.multi_face_landmarks[0].landmark

        # -----------------------------------------------------
        # Convert landmarks to pixel coordinates
        # -----------------------------------------------------

        h, w = small.shape[:2]

        points = []

        for lm in face_landmarks:

            px = int(lm.x * w)
            py = int(lm.y * h)

            points.append(
                (px, py)
            )

        # -----------------------------------------------------
        # Face bounding box
        # -----------------------------------------------------

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        min_x = max(0, min(xs))
        max_x = min(w - 1, max(xs))

        min_y = max(0, min(ys))
        max_y = min(h - 1, max(ys))

        # -----------------------------------------------------
        # Convert coordinates to original frame
        # -----------------------------------------------------

        if scale != 1.0:

            x = int(min_x / scale)
            y = int(min_y / scale)

            fw = int(
                (max_x - min_x) / scale
            )

            fh = int(
                (max_y - min_y) / scale
            )

        else:

            x = min_x
            y = min_y

            fw = max_x - min_x
            fh = max_y - min_y

        # Safety
        x = max(0, x)
        y = max(0, y)

        fw = min(
            fw,
            frame.shape[1] - x
        )

        fh = min(
            fh,
            frame.shape[0] - y
        )

        result["face_detected"] = True

        # -----------------------------------------------------
        # CNN prediction on face crop
        # -----------------------------------------------------
        # Run CNN every 5 frames to reduce CPU usage.
        self.cnn_counter += 1

        if self.cnn_model is not None and self.cnn_counter % 5 == 0:

            face_roi = frame[
                y:y + fh,
                x:x + fw
            ]

            cnn_label, cnn_probability = self.cnn_predict(
                face_roi
            )

            self.cnn_status = cnn_label
            self.cnn_drowsy_probability = cnn_probability

        # -----------------------------------------------------
        # Draw face
        # -----------------------------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + fw, y + fh),
            (0, 255, 0),
            2
        )

        # =====================================================
        # EAR
        # =====================================================

        left_ear = self.calculate_ear(
            self.LEFT_EYE,
            points
        )

        right_ear = self.calculate_ear(
            self.RIGHT_EYE,
            points
        )

        ear = (
            left_ear + right_ear
        ) / 2.0

        # -----------------------------------------------------
        # EAR smoothing
        # -----------------------------------------------------

        self.ear_history.append(ear)

        if len(self.ear_history) > 5:

            self.ear_history.pop(0)

        smooth_ear = float(
            np.mean(self.ear_history)
        )

        # =====================================================
        # DRAW EYES
        # =====================================================

        left_eye_points = [
            points[i]
            for i in self.LEFT_EYE
        ]

        right_eye_points = [
            points[i]
            for i in self.RIGHT_EYE
        ]

        for px, py in (
            left_eye_points +
            right_eye_points
        ):

            if scale != 1.0:

                px = int(px / scale)
                py = int(py / scale)

            cv2.circle(
                frame,
                (px, py),
                2,
                (255, 200, 0),
                -1
            )

        # =====================================================
        # MAR
        # =====================================================

        mar = self.calculate_mar(points)

        # =====================================================
        # HEAD CENTER
        # =====================================================

        nose = points[1]

        nose_x = nose[0]
        nose_y = nose[1]

        if scale != 1.0:

            nose_x /= scale
            nose_y /= scale

        center = (
            nose_x,
            nose_y
        )

        if self.last_center is None:

            movement = 0

        else:

            movement = (
                abs(
                    center[0] -
                    self.last_center[0]
                )
                /
                max(fw, 1)
                +
                abs(
                    center[1] -
                    self.last_center[1]
                )
                /
                max(fh, 1)
            )

            movement = min(
                1.0,
                movement
            )

        self.last_center = center

        # =====================================================
        # CALIBRATION
        # =====================================================

        if not self.calibrated:

            if smooth_ear > 0.20:

                self.baseline.append(
                    smooth_ear
                )

            elapsed = (
                time.time()
                -
                self.started
            )

            if elapsed >= CALIBRATION_SECONDS:

                if self.baseline:

                    self.base = float(
                        np.median(
                            self.baseline
                        )
                    )

                else:

                    self.base = 0.30

                self.calibrated = True

        # =====================================================
        # DYNAMIC EYE THRESHOLD
        # =====================================================

        eye_threshold = EYE_CLOSURE_THRESHOLD

        if (
            self.calibrated
            and self.base is not None
            and self.base > 0
        ):

            # Personalised threshold
            dynamic_threshold = (
                self.base * 0.72
            )

            # Prevent unrealistic threshold
            eye_threshold = min(
                EYE_CLOSURE_THRESHOLD,
                dynamic_threshold
            )

        # =====================================================
        # EYE CLOSURE
        # =====================================================

        if smooth_ear < eye_threshold:

            if self.closed_since is None:

                self.closed_since = time.time()

            closed_duration = (
                time.time()
                -
                self.closed_since
            )

            # A normal blink usually lasts only 100-400 ms. Keep it visible
            # in the UI, but do not treat it as drowsiness.
            eye_status = (
                "BLINK"
                if closed_duration < 0.50
                else "CLOSED"
            )

        else:

            self.closed_since = None

            closed_duration = 0

            eye_status = "OPEN"

        # =====================================================
        # FATIGUE SCORE
        # =====================================================

        score = 0

        # -----------------------------------------------------
        # Eye closure
        # -----------------------------------------------------

        if closed_duration >= EYE_CLOSURE_SECONDS:

            score += 45

        # A brief eye closure is a normal blink. The former logic added
        # 25 points immediately, which could cause a false voice alert.
        elif closed_duration >= 0.75:

            score += 25

        # -----------------------------------------------------
        # Yawning
        # -----------------------------------------------------

        if mar >= YAWN_THRESHOLD:

            score += 25

        # -----------------------------------------------------
        # Head movement
        # -----------------------------------------------------

        if movement >= HEAD_MOVEMENT_THRESHOLD:

            score += 15

        # -----------------------------------------------------
        # Personal baseline
        # -----------------------------------------------------

        if (
            self.base is not None
            and self.base > 0
            and smooth_ear < self.base * 0.78
        ):

            score += 15

        # -----------------------------------------------------
        # CNN contribution
        # -----------------------------------------------------
        if self.cnn_model is not None:

            if self.cnn_drowsy_probability >= 0.80:
                score += 25

            elif self.cnn_drowsy_probability >= 0.60:
                score += 15

            elif self.cnn_drowsy_probability >= 0.40:
                score += 5

        score = int(
            min(100, score)
        )

        # =====================================================
        # RISK
        # =====================================================

        if score <= 25:

            risk = "LOW"

        elif score <= 50:

            risk = "MEDIUM"

        elif score <= 75:

            risk = "HIGH"

        else:

            risk = "CRITICAL"

        # =====================================================
        # ALERT
        # =====================================================

        alerts = {

            "LOW":
                "NORMAL",

            "MEDIUM":
                "VOICE WARNING",

            "HIGH":
                "STRONG WARNING",

            "CRITICAL":
                "CRITICAL ALERT"
        }

        # =====================================================
        # APFI
        # =====================================================

        if (
            self.base is not None
            and self.base > 0
        ):

            apfi = np.clip(
                (
                    self.base -
                    smooth_ear
                )
                /
                self.base,
                0,
                1
            )

        else:

            apfi = 0

        # =====================================================
        # FINAL RESULT
        # =====================================================

        result.update({

            "face_detected":
                True,

            "eye_status":
                eye_status,

            "mouth_status":
                "YAWNING"
                if mar >= YAWN_THRESHOLD
                else "NORMAL",

            "head_status":
                "MOVEMENT"
                if movement >= HEAD_MOVEMENT_THRESHOLD
                else "NORMAL",

            "ear":
                round(
                    float(smooth_ear),
                    3
                ),

            "mar":
                round(
                    float(mar),
                    3
                ),

            "head_movement":
                round(
                    float(movement),
                    3
                ),

            "fatigue_score":
                score,

            "risk":
                risk,

            "alert":
                alerts[risk],

            "apfi":
                round(
                    float(apfi),
                    3
                ),

            "calibration":
                "COMPLETE"
                if self.calibrated
                else "ACTIVE",

            "cnn_status":
                self.cnn_status,

            "cnn_drowsy_probability":
                round(
                    float(self.cnn_drowsy_probability),
                    3
                )
        })

        return frame, result
