import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


class EARPlotter:

    def __init__(
        self,
        max_points=100,
        threshold=0.25
    ):

        self.max_points = max_points
        self.threshold = threshold

        self.ear_values = []
        self.frame_numbers = []

        plt.style.use("dark_background")

        self.fig, self.ax = plt.subplots(
            figsize=(6, 4),
            dpi=100
        )

        self.canvas = FigureCanvas(self.fig)

        self.line, = self.ax.plot(
            [],
            [],
            color='lime',
            linewidth=2
        )

        self.threshold_line = self.ax.plot(
            [],
            [],
            '--',
            color='red',
            linewidth=2
        )[0]

        self.ax.set_title("EAR em Tempo Real")
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("EAR")

        self.ax.set_ylim(0.1, 0.5)
        self.ax.grid(True)

    def update(self, ear, frame_count):

        self.ear_values.append(ear)
        self.frame_numbers.append(frame_count)

        if len(self.ear_values) > self.max_points:
            self.ear_values.pop(0)
            self.frame_numbers.pop(0)

        self.line.set_xdata(self.frame_numbers)
        self.line.set_ydata(self.ear_values)

        self.threshold_line.set_xdata(
            self.frame_numbers
        )

        self.threshold_line.set_ydata(
            [self.threshold] * len(self.frame_numbers)
        )

        if len(self.frame_numbers) > 1:
            self.ax.set_xlim(
                self.frame_numbers[0],
                self.frame_numbers[-1]
            )

        self.canvas.draw()

    def get_image(self, width, height):

        graph_image = np.asarray(
            self.canvas.buffer_rgba()
        )

        graph_image = cv2.cvtColor(
            graph_image,
            cv2.COLOR_RGBA2BGR
        )

        graph_image = cv2.resize(
            graph_image,
            (width, height)
        )

        return graph_image