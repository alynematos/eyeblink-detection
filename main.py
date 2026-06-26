import cv2

from facemesh import FaceMeshDetector
from ear import calculate_ear
from blink_detector import BlinkDetector
from ear_plotter import EARPlotter

from constants import (
    LEFT_EYE,
    RIGHT_EYE,
    EAR_THRESHOLD,
    CONSECUTIVE_FRAMES,
    MAX_GRAPH_POINTS,
    CAMERA_INDEX
)

cap = cv2.VideoCapture(CAMERA_INDEX)

detector = FaceMeshDetector()
blink_detector = BlinkDetector(
    threshold=EAR_THRESHOLD,
    consecutive_frames=CONSECUTIVE_FRAMES
)

plotter = EARPlotter(
    max_points=MAX_GRAPH_POINTS,
    threshold=EAR_THRESHOLD
)

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame, landmarks = detector.find_face_mesh(frame)

    if landmarks:

        # =========================
        # DESENHA LANDMARKS
        # =========================

        for point in LEFT_EYE:
            cv2.circle(
                frame,
                landmarks[point],
                2,
                (0, 255, 0),
                -1
            )

        for point in RIGHT_EYE:
            cv2.circle(
                frame,
                landmarks[point],
                2,
                (0, 255, 0),
                -1
            )

        # =========================
        # CALCULA EAR
        # =========================

        left_ear = calculate_ear(
            LEFT_EYE,
            landmarks
        )

        right_ear = calculate_ear(
            RIGHT_EYE,
            landmarks
        )

        ear = (left_ear + right_ear) / 2

        # =========================
        # DETECÇÃO DE PISCADA
        # =========================

        blinks = blink_detector.detect(ear)

        status = (
            "FECHADO"
            if ear < blink_detector.threshold
            else "ABERTO"
        )

        # =========================
        # ATUALIZA GRÁFICO
        # =========================

        plotter.update(
            ear,
            frame_count
        )

        graph_image = plotter.get_image(
            frame.shape[1],
            frame.shape[0]
        )

        # =========================
        # TEXTO
        # =========================

        cv2.putText(
            frame,
            f"EAR: {ear:.2f}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Blinks: {blinks}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Status: {status}",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        # =========================
        # VIDEO + GRÁFICO
        # =========================

        combined = cv2.hconcat(
            [frame, graph_image]
        )

        cv2.imshow(
            "EAR Monitoring",
            combined
        )

        frame_count += 1

    # Sai ao pressionar Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()