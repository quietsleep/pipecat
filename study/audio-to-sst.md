# sounddevice のマイク音声を入力 → VAD → STT で文字出力する

## 結論

**できます。**

Pipecat には `transport.input() → VADProcessor → STTService → (文字出力)` という構成がそのまま用意されており、
「リアルタイム音声入力 → 発話区間判定（VAD）→ STT（音声認識）→ 文字出力」は標準機能の組み合わせで実現できます
（参照: `examples/transcription/transcription-whisper-local.py`）。

ただし注意点が 1 つあります。**Pipecat に同梱のローカル音声トランスポート `LocalAudioTransport` は `sounddevice` ではなく `PyAudio` を使っています**
（`src/pipecat/transports/local/audio.py:25` で `import pyaudio`）。

そのため、`sounddevice` を入力源にしたい場合は、`BaseInputTransport` を継承した
**sounddevice 用の入力トランスポートを自前で 30 行ほど書く**だけで対応できます。やることは同梱版とまったく同じで、
「マイクのコールバックで取得した生 PCM を `InputAudioRawFrame` に包んで `push_audio_frame()` に渡す」だけです
（同梱 PyAudio 版の `_audio_in_callback` と同じパターン: `src/pipecat/transports/local/audio.py:103`）。

---

## 全体構成

```mermaid
flowchart LR
    Mic([マイク]) -->|sounddevice<br/>RawInputStream| IT[SoundDeviceInputTransport<br/>＝自前のBaseInputTransport]
    IT -->|InputAudioRawFrame| VP[VADProcessor<br/>SileroVADAnalyzer]
    VP -->|InputAudioRawFrame<br/>+ VADUser…SpeakingFrame| STT[WhisperSTTService<br/>（SegmentedSTTService）]
    STT -->|TranscriptionFrame| TL[TranscriptionLogger<br/>＝printで文字出力]
```

各段の役割（詳細は `study/how-to-audio-input.md` 参照）：

| 段 | クラス | 役割 |
| --- | --- | --- |
| 入口 | `SoundDeviceInputTransport`（自前） | マイクの生 PCM を `InputAudioRawFrame` にして流す |
| VAD | `VADProcessor` + `SileroVADAnalyzer` | 発話区間を判定し `VADUserStartedSpeakingFrame`/`VADUserStoppedSpeakingFrame` を発行 |
| STT | `WhisperSTTService`（`SegmentedSTTService`） | VAD で区切られた 1 発話を文字起こしし `TranscriptionFrame` を発行 |
| 出力 | `TranscriptionLogger`（自前） | `TranscriptionFrame.text` を print |

VAD は STT の**前段**で発話区間を切り出します。Whisper は「1 発話ぶんをまとめて認識する」セグメント方式（`SegmentedSTTService`）なので、
`VADUserStoppedSpeakingFrame`（発話終了）を合図に音声バッファをまとめて認識します。そのため **VADProcessor は必須**です。

---

## 必要なパッケージのインストール

```bash
# pipecat 本体 + Silero VAD + ローカル Whisper STT
pip install "pipecat-ai[silero,whisper]"

# sounddevice（PortAudio バインディング）と numpy
pip install sounddevice numpy

# OS 側に PortAudio が必要な場合:
#   macOS:        brew install portaudio
#   Debian/Ubuntu: sudo apt-get install -y libportaudio2
```

- `silero` extra … Silero VAD（`src/pipecat/audio/vad/silero.py`）
- `whisper` extra … `faster-whisper`（`pyproject.toml:135`）。初回実行時にモデルが自動ダウンロードされます。
- Whisper のデフォルトモデルは英語特化の `distil-medium.en` です（`src/pipecat/services/whisper/stt.py`）。
  日本語を認識したい場合は多言語モデルを指定してください（後述）。

---

## 完成コード（sounddevice → VAD → Whisper STT → 文字出力）

そのまま `audio_to_stt.py` などに保存して `python audio_to_stt.py` で実行できます。
マイクに向かって話し、話し終えると（無音 = VAD の `stop_secs` 経過で）文字起こしが print されます。Ctrl+C で終了します。

```python
#
# sounddevice のマイク入力 → VAD → STT → 文字出力
#
import asyncio
import sys

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

import sounddevice as sd

logger.remove(0)
logger.add(sys.stderr, level="INFO")


# ---------------------------------------------------------------------------
# 1) sounddevice を使った入力トランスポート
#    同梱の PyAudio 版 (src/pipecat/transports/local/audio.py) と同じパターンで、
#    マイクのコールバックから InputAudioRawFrame を push_audio_frame() に渡すだけ。
# ---------------------------------------------------------------------------
class SoundDeviceInputTransport(BaseInputTransport):
    """sounddevice (PortAudio) からマイク音声を取り込む入力トランスポート。"""

    def __init__(self, params: TransportParams, *, device: int | None = None):
        super().__init__(params)
        self._device = device          # None なら既定の入力デバイス
        self._in_stream: sd.RawInputStream | None = None
        self._sample_rate = 0

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._in_stream:
            return

        # サンプルレートは params もしくは StartFrame から決定。
        # Silero VAD は 16000 または 8000 のみ対応なので 16000 を使う。
        self._sample_rate = self._params.audio_in_sample_rate or frame.audio_in_sample_rate

        # 20ms ぶんのフレーム数（16kHz なら 320 フレーム）。
        blocksize = int(self._sample_rate / 100) * 2

        self._in_stream = sd.RawInputStream(
            samplerate=self._sample_rate,
            blocksize=blocksize,
            dtype="int16",                       # 16bit PCM
            channels=self._params.audio_in_channels,
            device=self._device,
            callback=self._audio_in_callback,
        )
        self._in_stream.start()

        await self.set_transport_ready(frame)

    async def cleanup(self):
        await super().cleanup()
        if self._in_stream:
            self._in_stream.stop()
            self._in_stream.close()
            self._in_stream = None

    def _audio_in_callback(self, indata, frame_count, time_info, status):
        """sounddevice のオーディオスレッドから呼ばれるコールバック。"""
        if status:
            logger.warning(f"sounddevice status: {status}")

        # indata は CFFI バッファ。bytes() で生 PCM を取り出す。
        frame = InputAudioRawFrame(
            audio=bytes(indata),
            sample_rate=self._sample_rate,
            num_channels=self._params.audio_in_channels,
        )

        # オーディオスレッド → イベントループへ安全に投入する。
        asyncio.run_coroutine_threadsafe(
            self.push_audio_frame(frame), self.get_event_loop()
        )


# ---------------------------------------------------------------------------
# 2) 文字起こしを print する出力プロセッサ
# ---------------------------------------------------------------------------
class TranscriptionLogger(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            print(f"[確定]   {frame.text}")
        elif isinstance(frame, InterimTranscriptionFrame):
            # Whisper(セグメント方式)では基本出ないが、ストリーミングSTTでは出る
            print(f"[途中]   {frame.text}")

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# 3) パイプラインを組んで実行
# ---------------------------------------------------------------------------
async def main():
    transport = SoundDeviceInputTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_in_channels=1,
            audio_in_sample_rate=16000,   # Silero VAD 用に 16kHz
        ),
        device=None,                      # 既定マイク。番号指定も可（後述）
    )

    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer())

    # 英語: そのまま。日本語にしたい場合は下の「日本語対応」を参照。
    stt = WhisperSTTService()

    pipeline = Pipeline([
        transport.input(),
        vad,
        stt,
        TranscriptionLogger(),
    ])

    worker = PipelineWorker(pipeline)

    runner = WorkerRunner(handle_sigint=False if sys.platform == "win32" else True)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())
```

### このコードのポイント

- 同梱の PyAudio 版（`src/pipecat/transports/local/audio.py:46-113`）を sounddevice に置き換えただけで、
  `BaseInputTransport` の `start()` / `cleanup()` / コールバックという構造は同じです。
- コールバックはオーディオスレッドで動くため、`asyncio.run_coroutine_threadsafe(..., self.get_event_loop())`
  でイベントループへ受け渡しています（同梱版と同じ手法）。
- パイプラインの並び `transport.input() → VADProcessor → STT → Logger` は
  `examples/transcription/transcription-whisper-local.py:55` と同型です（出力トランスポートを省いただけ）。
- `WhisperSTTService` は `SegmentedSTTService` を継承しており、VAD の `VADUserStoppedSpeakingFrame` を
  合図に 1 発話ぶんをまとめて認識して `TranscriptionFrame` を返します（`src/pipecat/services/stt_service.py:704,765`）。

---

## 入力デバイスの確認・指定

接続中のオーディオデバイス一覧と既定デバイスは sounddevice で確認できます。

```python
import sounddevice as sd
print(sd.query_devices())          # デバイス一覧（番号付き）
print(sd.default.device)           # (入力, 出力) の既定デバイス番号
```

特定のマイクを使うには、上の一覧で表示された番号を `SoundDeviceInputTransport(..., device=<番号>)` に渡します。

---

## 日本語を認識したい場合

デフォルトの Whisper モデルは英語特化（`distil-medium.en`）です。日本語は多言語モデルに切り替えます。

```python
from pipecat.services.whisper.stt import WhisperSTTService, Model
from pipecat.transcriptions.language import Language

stt = WhisperSTTService(
    settings=WhisperSTTService.Settings(
        model=Model.LARGE,          # 多言語モデル（例: large-v3）
        language=Language.JA,       # 日本語
    ),
)
```

- 利用可能なモデルは `WhisperSTTService.Model`（`src/pipecat/services/whisper/stt.py`）を参照。
- 大きいモデルは精度が上がる一方で CPU では遅くなります。GPU があれば `WhisperSTTService(..., device="cuda")` を指定してください。

---

## （任意）ストリーミング STT に差し替える

「話している途中の経過（interim）も逐次出したい」「レイテンシを下げたい」場合は、
セグメント方式の Whisper の代わりに**ストリーミング STT**（例: Deepgram）に差し替えられます。
パイプラインの並びはそのままで、STT サービスを入れ替えるだけです。

```bash
pip install "pipecat-ai[silero,deepgram]"
export DEEPGRAM_API_KEY=...   # 要 API キー
```

```python
from pipecat.services.deepgram.stt import DeepgramSTTService

stt = DeepgramSTTService(api_key="...")   # 環境変数 or 引数で API キー
```

ストリーミング方式では、音声を逐次サーバーへ送り、`InterimTranscriptionFrame`（途中経過）と
`TranscriptionFrame`（確定）が随時届きます。発話区間の終端判定はサーバー側のエンドポインティングが担い、
Pipecat の VAD は終端合図（Finalize）に使われます（`src/pipecat/services/deepgram/stt.py`、詳細は `study/how-to-audio-input.md` 参照）。

---

## まとめ

- **可能**。標準の `transport.input() → VADProcessor → STTService → 出力` 構成でリアルタイム音声 → VAD → STT → 文字出力が実現できる
  （`examples/transcription/transcription-whisper-local.py`）。
- 同梱ローカルトランスポートは PyAudio 製のため、**sounddevice を使うなら `BaseInputTransport` を継承した小さな入力トランスポートを自作**する
  （マイクコールバック → `InputAudioRawFrame` → `push_audio_frame()`。PyAudio 版 `src/pipecat/transports/local/audio.py:103` と同型）。
- VAD は `VADProcessor(SileroVADAnalyzer())` を STT の前段に置く（Silero は 16k/8k のみ対応）。
- STT は **セグメント方式の Whisper（オフライン）** か **ストリーミングの Deepgram など** を、パイプラインの並びを変えずに差し替え可能。
- 出力は `TranscriptionFrame` / `InterimTranscriptionFrame` を拾う小さな `FrameProcessor` で print する。

### 参照

| ファイル | 内容 |
| --- | --- |
| `examples/transcription/transcription-whisper-local.py` | ローカルマイク + VAD + Whisper の最小例（本ガイドの土台） |
| `src/pipecat/transports/local/audio.py` | 同梱 PyAudio 版ローカルトランスポート（自作の手本） |
| `src/pipecat/transports/base_input.py` | `BaseInputTransport` / `push_audio_frame()` |
| `src/pipecat/processors/audio/vad_processor.py` | `VADProcessor` |
| `src/pipecat/audio/vad/silero.py` | Silero VAD（16k/8k のみ） |
| `src/pipecat/services/whisper/stt.py` | `WhisperSTTService`（セグメント方式 STT） |
| `src/pipecat/services/deepgram/stt.py` | `DeepgramSTTService`（ストリーミング STT） |
| `study/how-to-audio-input.md` | 音声入力・VAD・STT の内部動作の詳細解説 |
