"""NumPy inference for the data-only forest format exported by the Colab notebook."""
import numpy as np


class PortableForest:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            self.classes_ = source["classes"]
            self.feature_names_in_ = source["columns"]
            self.roots = source["roots"]
            self.left = source["left"]
            self.right = source["right"]
            self.feature = source["features"]
            self.threshold = source["thresholds"]
            self.probabilities = source["probabilities"]

    def predict_proba(self, frame):
        if list(frame.columns) != self.feature_names_in_.tolist():
            raise ValueError("Model feature schema mismatch")
        values = frame.to_numpy(dtype=np.float32)
        out = np.zeros((len(values), len(self.classes_)))
        for root in self.roots:
            index = np.full(len(values), root, dtype=np.int64)
            for _ in range(64):
                active = np.flatnonzero(self.left[index] >= 0)
                if not len(active):
                    break
                node = index[active]
                goes_left = values[active, self.feature[node]] <= self.threshold[node]
                index[active] = np.where(goes_left, self.left[node], self.right[node])
            else:
                raise ValueError("Invalid forest depth")
            out += self.probabilities[index]
        return out / len(self.roots)

    def predict(self, frame):
        return self.classes_[self.predict_proba(frame).argmax(axis=1)]

