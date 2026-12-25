from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch

from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

from rime import RimeTTSService


class RimeStreamTest(IsolatedAsyncioTestCase):
    async def test_mist_stream_keeps_pcm_samples_together(self):
        async def chunks():
            yield b"\x01"
            yield b"\x02\x03\x04\x05"
            yield b"\x06"

        response = MagicMock(status=200)
        response.content.iter_any.return_value = chunks()
        session = MagicMock()
        session.post.return_value.__aenter__.return_value = response

        with patch("rime.aiohttp.ClientSession") as factory:
            factory.return_value.__aenter__.return_value = session
            service = RimeTTSService(api_key="test-key", voice="cove", sample_rate=24000)
            frames = [frame async for frame in service.run_tts("hello")]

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
