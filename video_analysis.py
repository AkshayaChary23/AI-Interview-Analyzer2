import math
import cv2
import mediapipe as mp
import numpy as np


class VideoAnalyzer:
    def __init__(self):
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.reset_metrics()

    def reset_metrics(self):
        self.total_frames = 0
        self.face_detected_frames = 0
        self.eye_contact_positive = 0
        self.centered_frames = 0
        self.smile_frames = 0
        self.stable_head_frames = 0
        self.last_nose_x = None
        self.last_nose_y = None

    def _distance(self, p1, p2):
        return math.dist((p1.x, p1.y), (p2.x, p2.y))

    def analyze_frame(self, frame: np.ndarray):
        self.total_frames += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        detection_results = self.face_detection.process(rgb)
        mesh_results = self.face_mesh.process(rgb)

        metrics = {
            "face_detected": False,
            "eye_contact": 0.0,
            "face_centered": 0.0,
            "smile": 0.0,
            "head_stability": 0.0,
        }

        if detection_results.detections:
            self.face_detected_frames += 1
            metrics["face_detected"] = True

            det = detection_results.detections[0]
            bbox = det.location_data.relative_bounding_box
            x = max(int(bbox.xmin * w), 0)
            y = max(int(bbox.ymin * h), 0)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (120, 255, 120), 2)

            face_cx = x + bw / 2
            face_cy = y + bh / 2
            screen_cx = w / 2
            screen_cy = h / 2
            dx = abs(face_cx - screen_cx) / screen_cx
            dy = abs(face_cy - screen_cy) / screen_cy
            centered_score = max(0.0, 1.0 - ((dx + dy) / 2.0))
            metrics["face_centered"] = centered_score * 100
            if centered_score >= 0.7:
                self.centered_frames += 1

        if mesh_results.multi_face_landmarks:
            lm = mesh_results.multi_face_landmarks[0].landmark

            nose = lm[1]
            left_eye_outer = lm[33]
            right_eye_outer = lm[263]
            mouth_left = lm[61]
            mouth_right = lm[291]
            upper_lip = lm[13]
            lower_lip = lm[14]

            nose_center_bias = abs(nose.x - 0.5)
            eye_contact_score = max(0.0, 1.0 - (nose_center_bias / 0.18))
            metrics["eye_contact"] = min(100.0, eye_contact_score * 100)
            if eye_contact_score >= 0.6:
                self.eye_contact_positive += 1

            mouth_width = self._distance(mouth_left, mouth_right)
            mouth_height = self._distance(upper_lip, lower_lip)
            smile_ratio = mouth_width / (mouth_height + 1e-6)
            smile_score = min(100.0, max(0.0, (smile_ratio - 4.0) * 25.0))
            metrics["smile"] = smile_score
            if smile_score >= 40:
                self.smile_frames += 1

            if self.last_nose_x is not None and self.last_nose_y is not None:
                shift = math.dist((nose.x, nose.y), (self.last_nose_x, self.last_nose_y))
                stability_score = max(0.0, 1.0 - (shift / 0.05))
            else:
                stability_score = 1.0
            metrics["head_stability"] = min(100.0, stability_score * 100)
            if stability_score >= 0.6:
                self.stable_head_frames += 1

            self.last_nose_x = nose.x
            self.last_nose_y = nose.y

            cv2.circle(frame, (int(nose.x * w), int(nose.y * h)), 4, (255, 50, 50), -1)
            cv2.putText(frame, f"Eye Contact: {metrics['eye_contact']:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Face Centered: {metrics['face_centered']:.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Smile: {metrics['smile']:.1f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame, metrics

    def get_summary(self):
        total = max(self.total_frames, 1)
        face_detection_score = (self.face_detected_frames / total) * 100
        eye_contact_score = (self.eye_contact_positive / total) * 100
        face_centered_score = (self.centered_frames / total) * 100
        smile_score = (self.smile_frames / total) * 100
        head_stability_score = (self.stable_head_frames / total) * 100

        visual_confidence = (
            0.30 * eye_contact_score +
            0.25 * face_centered_score +
            0.20 * head_stability_score +
            0.15 * face_detection_score +
            0.10 * smile_score
        )

        return {
            "face_detection_score": round(face_detection_score, 2),
            "eye_contact_score": round(eye_contact_score, 2),
            "face_centered_score": round(face_centered_score, 2),
            "smile_score": round(smile_score, 2),
            "head_stability_score": round(head_stability_score, 2),
            "visual_confidence_score": round(visual_confidence, 2),
            "total_frames": self.total_frames,
        }
