import io
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from src import api


class FakeClassifier:
    classes_ = np.array(
        [
            "neutral",
            "calm",
            "happy",
            "sad",
            "angry",
            "fearful",
            "disgust",
            "surprised",
        ]
    )

    def predict_proba(self, embedding):
        return np.array(
            [[0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.30]]
        )


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        api.classifier = FakeClassifier()
        self.transport = httpx.ASGITransport(app=api.app)
        self.client = httpx.AsyncClient(
            transport=self.transport,
            base_url="http://testserver",
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        api.classifier = None

    async def test_prediction_returns_stress_approximation(self):
        with patch.object(
            api,
            "extract_embedding",
            return_value=(np.zeros((1, 768)), 1.25),
        ):
            response = await self.client.post(
                "/predict",
                files={
                    "file": (
                        "recording.wav",
                        io.BytesIO(b"wav"),
                        "audio/wav",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["stress"]["score"], 50.0)
        self.assertEqual(body["stress"]["level"], "elevated")
        self.assertIn("non-diagnostic", body["stress_disclaimer"])
        self.assertEqual(body["threat"]["score"], 47.2)
        self.assertEqual(body["threat"]["action_tier"], "log_and_review")
        self.assertIn("not proof of danger", body["threat"]["disclaimer"])

    async def test_rejects_non_wav_upload(self):
        response = await self.client.post(
            "/predict",
            files={
                "file": (
                    "recording.mp3",
                    io.BytesIO(b"mp3"),
                    "audio/mpeg",
                )
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Only WAV files are supported",
        )

    async def test_rejects_empty_upload(self):
        response = await self.client.post(
            "/predict",
            files={
                "file": (
                    "recording.wav",
                    io.BytesIO(b""),
                    "audio/wav",
                )
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Empty uploaded file")


if __name__ == "__main__":
    unittest.main()
