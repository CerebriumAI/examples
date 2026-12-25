from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch

from pipecat.frames.frames import (
    ErrorFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)

from rime import RimeTTSService


class RimeStreamTest(IsolatedAsyncioTestCase):
    async def stream(self, status, *parts):
        async def chunks():
            for part in parts:
                yield part

        response = MagicMock(status=status)
        response.content.iter_any.return_value = chunks()
        session = MagicMock()
        session.post.return_value.__aenter__.return_value = response

        with patch("rime.aiohttp.ClientSession") as factory, patch("rime.logger"):
            factory.return_value.__aenter__.return_value = session
            service = RimeTTSService(api_key="test-key", voice="cove", sample_rate=24000)
            frames = [frame async for frame in service.run_tts("hello")]
        return session, frames

    async def test_mist_stream_keeps_pcm_samples_together(self):
        session, frames = await self.stream(200, b"\x01", b"\x02\x03\x04\x05", b"\x06")

        session.post.assert_called_once_with(
            "https://mist.api.rime.ai/",
            json={"speaker": "cove", "text": "hello", "samplingRate": 24000},
            headers={
                "Authorization": "Bearer test-key",
                "Accept": "audio/L16",
                "Content-Type": "application/json",
            },
        )
        self.assertIsInstance(frames[0], TTSStartedFrame)
        self.assertIsInstance(frames[-1], TTSStoppedFrame)
        audio = frames[1:-1]
        for frame in audio:
            self.assertIsInstance(frame, TTSAudioRawFrame)
            self.assertEqual(frame.sample_rate, 24000)
            self.assertEqual(len(frame.audio) % 2, 0)
        self.assertEqual(b"".join(frame.audio for frame in audio), bytes(range(1, 7)))

    async def test_truncated_sample_stops_the_stream_and_reports_an_error(self):
        _, frames = await self.stream(200, b"\x01")
        self.assertEqual(
            [type(frame) for frame in frames],
            [TTSStartedFrame, TTSStoppedFrame, ErrorFrame],
        )
        self.assertIn("Incomplete PCM sample", frames[-1].error)

    async def test_http_error_never_starts_a_stream(self):
        _, frames = await self.stream(401)
        self.assertEqual([type(frame) for frame in frames], [ErrorFrame])
        self.assertIn("401", frames[0].error)
