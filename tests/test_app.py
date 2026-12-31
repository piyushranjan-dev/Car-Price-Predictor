import unittest

import app


class CarPricePredictorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.app.test_client()

    def test_index_renders(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        body = res.get_data(as_text=True)
        self.assertIn("Car Price Predictor", body)
        self.assertIn("COMPANY_MODELS", body)
        self.assertNotIn("tensorflow", body.lower())

    def test_health_endpoint(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["total_records"], 0)

    def test_models_endpoint(self) -> None:
        res = self.client.get("/api/models?company=Maruti")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["company"], "Maruti")
        self.assertIn("Maruti Suzuki Swift", data["models"])

        missing = self.client.get("/api/models?company=NoSuchBrand")
        self.assertEqual(missing.status_code, 404)

    def test_predict_json_and_form(self) -> None:
        payload = {
            "company": "Maruti",
            "car_models": "Maruti Suzuki Swift",
            "year": 2019,
            "fuel_type": "Petrol",
            "kilo_driven": 100,
        }
        res_json = self.client.post("/predict", json=payload)
        self.assertEqual(res_json.status_code, 200)
        data = res_json.get_json()
        self.assertGreater(data["prediction"], 100_000)
        self.assertLess(data["prediction"], 2_000_000)
        self.assertTrue(data["formatted_price"].startswith("₹"))
        self.assertFalse(data["clamped"])
        self.assertTrue(len(data["comparables"]) > 0)

        res_form = self.client.post("/predict", data=payload)
        self.assertEqual(res_form.status_code, 200)
        self.assertAlmostEqual(
            res_form.get_json()["prediction"], data["prediction"], places=2
        )

    def test_predict_validation_errors(self) -> None:
        cases = [
            {"company": "", "car_models": "Maruti Suzuki Swift", "year": 2019, "fuel_type": "Petrol", "kilo_driven": 100},
            {"company": "Maruti", "car_models": "Honda City", "year": 2019, "fuel_type": "Petrol", "kilo_driven": 100},
            {"company": "Maruti", "car_models": "Maruti Suzuki Swift", "year": 2019, "fuel_type": "Petrol", "kilo_driven": "abc"},
            {"company": "Maruti", "car_models": "Maruti Suzuki Swift", "year": 2019, "fuel_type": "Petrol", "kilo_driven": -50},
            {"company": "Maruti", "car_models": "Maruti Suzuki Swift", "year": 1800, "fuel_type": "Petrol", "kilo_driven": 100},
        ]
        for case in cases:
            res = self.client.post("/predict", json=case)
            self.assertEqual(res.status_code, 400, msg=f"Expected 400 for {case}")
            self.assertIn("error", res.get_json())

    def test_predict_clamps_negative_output(self) -> None:
        res = self.client.post(
            "/predict",
            json={
                "company": "Tata",
                "car_models": "Tata Nano",
                "year": 1995,
                "fuel_type": "Petrol",
                "kilo_driven": 500000,
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["clamped"])
        self.assertEqual(data["prediction"], 0.0)
        self.assertEqual(data["formatted_price"], "₹0")


if __name__ == "__main__":
    unittest.main()
