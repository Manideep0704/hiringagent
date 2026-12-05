"""Check missing-value handling and training-only preprocessing."""
import unittest
import numpy as np
import pandas as pd
from train import build_pipeline


class PipelineTests(unittest.TestCase):
    def test_missing_values_and_no_refit_at_prediction(self):
        train = pd.DataFrame({"a": [1., 2., np.nan, 4., 5., 6.],
                              "b": [2., np.nan, 4., 6., 8., 9.]})
        model = build_pipeline().fit(train, [0, 0, 0, 1, 1, 1])
        np.testing.assert_allclose(model["imputer"].statistics_, [4., 6.])
        mean_before = model["scaler"].mean_.copy()
        predicted = model.predict(pd.DataFrame({"a": [np.nan, 1000.], "b": [3., np.nan]}))
        self.assertEqual(len(predicted), 2)
        np.testing.assert_array_equal(model["scaler"].mean_, mean_before)
        np.testing.assert_allclose(model["imputer"].statistics_, [4., 6.])


if __name__ == "__main__":
    unittest.main()
