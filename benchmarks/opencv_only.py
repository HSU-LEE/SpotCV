"""견줄 기준: OpenCV만으로 흔히 하는 방법. 상자를 오려 SIFT, 비율 검사 0.75, 짝이 10개 이상이면 findHomography"""
import cv2
import numpy as np

from spotcv.errors import LearnError
from spotcv.results import Results
from spotcv.types import Detection

ENOUGH = 10


class OpenCVOnly:
    def __init__(self):
        self.sift, self.matcher, self.known = cv2.SIFT_create(), cv2.BFMatcher(), []

    def learn(self, label, image, box):
        x, y, w, h = (max(int(v), 0) for v in box)
        points, features = self.sift.detectAndCompute(cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY), None)
        if features is None or len(features) < ENOUGH:
            raise LearnError("특징점이 모자람")
        self.known.append((label, points, features, np.float32([[0, 0], [w, 0], [w, h], [0, h]])))

    def detect(self, image):
        points, features = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        best = {}
        for label, own, f, corners in self.known if features is not None and len(features) >= 2 else ():
            good = [m for m, n in self.matcher.knnMatch(f, features, k=2) if m.distance < 0.75 * n.distance]
            if len(good) < ENOUGH:
                continue
            M, inside = cv2.findHomography(np.float32([own[m.queryIdx].pt for m in good]), np.float32([points[m.trainIdx].pt for m in good]), cv2.RANSAC, 5.0)
            if M is not None and (label not in best or inside.sum() > best[label][0]):
                best[label] = int(inside.sum()), Detection(label, inside.mean(), cv2.perspectiveTransform(corners[None], M)[0])
        return Results(d for _, d in best.values())
