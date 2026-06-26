class BlinkDetector:

    def __init__(self, threshold=0.22, consecutive_frames=3):

        self.threshold = threshold
        self.consecutive_frames = consecutive_frames
        self.frame_counter = 0
        self.total_blinks = 0

    def detect(self, ear):

        if ear < self.threshold:
            self.frame_counter += 1

        else:
            if self.frame_counter >= self.consecutive_frames:
                self.total_blinks += 1
            self.frame_counter = 0

        return self.total_blinks