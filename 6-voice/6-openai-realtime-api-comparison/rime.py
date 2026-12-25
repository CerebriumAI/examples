from typing import AsyncGenerator
import aiohttp
from aiohttp import ClientTimeout

from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.ai_services import TTSService


class RimeTTSService(TTSService):
    def __init__(
        self,
        *,
        api_key: str,
        voice: str = "cove",
        sample_rate: int = 16000,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._api_key = api_key
        self.set_voice(voice)

    def can_generate_metrics(self) -> bool:
        return True

    def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        async def generator():
            url = "https://mist.api.rime.ai/"
            payload = {
                "speaker": self._voice_id,
                "text": text,
                "samplingRate": self.sample_rate,
            }
            headers = {
                "Accept": "audio/L16",
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }

            started = False
            try:
                await self.start_ttfb_metrics()

                async with aiohttp.ClientSession(
                    timeout=ClientTimeout(total=300)
                ) as session:
                    async with session.post(
                        url, json=payload, headers=headers
                    ) as response:
                        if response.status != 200:
                            raise ValueError(f"Rime API error: {response.status}")

                        await self.start_tts_usage_metrics(text)
                        started = True
                        yield TTSStartedFrame()

                        await self.stop_ttfb_metrics()

                        # HTTP chunk boundaries can split a 16-bit PCM sample.
                        pending = b""
                        async for chunk in response.content.iter_any():
                            data = pending + chunk
                            end = len(data) - len(data) % 2
                            pending = data[end:]
                            if end:
                                yield TTSAudioRawFrame(
                                    audio=data[:end],
                                    sample_rate=self.sample_rate,
                                    num_channels=1,
                                )
                        if pending:
                            raise ValueError("Incomplete PCM sample from Rime")

                yield TTSStoppedFrame()

            except Exception as e:
                logger.exception(f"{self} exception: {e}")
                if started:
                    yield TTSStoppedFrame()
                yield ErrorFrame(f"Error getting audio: {str(e)}")

        return (frame async for frame in generator())
