import unittest
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


class TestClassification(unittest.TestCase):

    def setUp(self):
        wine = load_wine()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            wine.data,
            wine.target,
            test_size=0.20,
            random_state=42,
            stratify=wine.target
        )

    def test_prediction_shape(self):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        )

        model.fit(self.X_train, self.y_train)
        predictions = model.predict(self.X_test)

        self.assertEqual(len(predictions), len(self.y_test))

    def test_prediction_classes(self):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        )

        model.fit(self.X_train, self.y_train)
        predictions = model.predict(self.X_test)

        self.assertTrue(set(predictions).issubset({0, 1, 2}))

    def test_accuracy_range(self):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        )

        model.fit(self.X_train, self.y_train)
        predictions = model.predict(self.X_test)

        accuracy = accuracy_score(self.y_test, predictions)

        self.assertGreaterEqual(accuracy, 0)
        self.assertLessEqual(accuracy, 1)

    def test_empty_input(self):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        )

        model.fit(self.X_train, self.y_train)

        with self.assertRaises(ValueError):
            model.predict(np.array([]).reshape(0, 13))


if __name__ == "__main__":
    unittest.main()