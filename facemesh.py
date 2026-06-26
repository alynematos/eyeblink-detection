import cv2
import mediapipe as mp

class FaceMeshDetector:

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_draw = mp.solutions.drawing_utils

    def find_face_mesh(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        landmarks = {}

        if results.multi_face_landmarks:

            for face_landmarks in results.multi_face_landmarks:

                h, w, _ = frame.shape

                for id, lm in enumerate(face_landmarks.landmark):

                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    landmarks[id] = (x, y)

                    # cv2.circle(frame, (x, y), 1, (0,255,0), -1)

        return frame, landmarks