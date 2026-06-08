# リアルタイム音声入力と STT・発話区間判定（VAD）の仕組み

このドキュメントは、Pipecat がリアルタイムの音声入力に対して

1. どのように **STT（Speech-to-Text / 音声認識）** を行っているか
2. STT の**前段**でどのように**発話区間の判定（VAD / 前処理）**を行っているか
3. STT サービスの**内部**にどのような発話区間判定・前処理（バッファリングやエンドポインティング）が含まれているか

をソースコードを参照しながら解説します。参照箇所はすべて `ファイルパス:行番号` の形式で明示しています。

---

## 0. 全体像（パイプライン上のデータフロー）

Pipecat はすべてのデータを **Frame** として、**FrameProcessor** のパイプラインに流します（`AGENTS.md` の「Frame-Based Pipeline Processing」参照）。音声入力〜STT に関係する主要なプロセッサを並べると次のようになります。

```mermaid
flowchart LR
    Mic([マイク / WebRTC / 電話など]) --> IT[BaseInputTransport]
    IT -->|InputAudioRawFrame| VP[VADProcessor]
    VP -->|InputAudioRawFrame<br/>+ VADUser…SpeakingFrame| STT[STTService<br/>e.g. Deepgram / Whisper]
    STT -->|TranscriptionFrame<br/>InterimTranscriptionFrame| UTP[UserTurnProcessor]
    UTP -->|UserStartedSpeakingFrame<br/>UserStoppedSpeakingFrame| AGG[LLMUserAggregator → LLM …]
```

ポイントは **「音声の入口」「VAD（発話区間判定）」「STT」「ターン管理」が別々の FrameProcessor に分離されている**ことです。

- **音声の入口** … `BaseInputTransport`：生の音声を `InputAudioRawFrame` としてパイプラインに流す（フィルタ・リサンプル等の軽い前処理のみ）。
- **VAD（発話区間判定）** … `VADProcessor` → `VADController` → `VADAnalyzer`（Silero など）：音声から「話している/いない」を判定し、`VADUserStartedSpeakingFrame` / `VADUserStoppedSpeakingFrame` を発行。
- **STT** … `STTService`（およびサブクラス）：音声を文字に変換し、`TranscriptionFrame` / `InterimTranscriptionFrame` を発行。
- **ターン管理** … `UserTurnProcessor` / `UserTurnController` + 各種ストラテジ：VAD と STT の結果を統合して「ユーザーのターンの開始/終了」を確定し、`UserStartedSpeakingFrame` / `UserStoppedSpeakingFrame` を発行。

> 補足: ここで使われる Frame は `src/pipecat/frames/frames.py` に定義されています。
> - `InputAudioRawFrame`（トランスポートからの生音声）
> - `VADUserStartedSpeakingFrame` / `VADUserStoppedSpeakingFrame`（VAD が確定した発話開始/終了）
> - `UserStartedSpeakingFrame` / `UserStoppedSpeakingFrame`（ターン管理が確定した発話開始/終了）
> - `TranscriptionFrame`（確定文字起こし）/ `InterimTranscriptionFrame`（途中経過）

---

## 1. 音声入力の入口：`BaseInputTransport`

トランスポート（Daily/LiveKit/WebSocket/電話など）が受け取った生音声は `push_audio_frame()` でキューに積まれます。

`src/pipecat/transports/base_input.py:170`

```python
async def push_audio_frame(self, frame: InputAudioRawFrame):
    """Push an audio frame to the processing queue if audio input is enabled."""
    if self._params.audio_in_enabled and not self._paused:
        await self._audio_in_queue.put(frame)
```

キューは専用タスク `_audio_task_handler()` で消費されます。

`src/pipecat/transports/base_input.py:235`（抜粋）

```python
async def _audio_task_handler(self):
    ...
    while True:
        frame: InputAudioRawFrame = await asyncio.wait_for(
            self._audio_in_queue.get(), timeout=AUDIO_INPUT_TIMEOUT_SECS  # 0.5s
        )
        # オーディオフィルタ（ノイズ抑制など）があれば適用
        if self._params.audio_in_filter:
            frame.audio = await self._params.audio_in_filter.filter(frame.audio)
        # フィルタがバッファリング中などで中身が無いフレームはスキップ
        if not frame.audio:
            self._audio_in_queue.task_done()
            continue
        # パススルーが有効なら、そのまま下流へ流す
        if self._params.audio_in_passthrough:
            await self.push_frame(frame)
        self._audio_in_queue.task_done()
```

ここで分かる重要な点：

- **入口トランスポートは VAD を内蔵していません**。ここで行う前処理は「オーディオフィルタ（`audio_in_filter`）」と「空フレームの除去」「パススルー判断」だけです（`base_input.py:250-260`）。
- サンプルレートは `StartFrame` または params から決定されます（`base_input.py` の `_sample_rate` 設定、フィルタは `audio_in_filter.start(self._sample_rate)` で初期化）。
- つまり、**発話区間判定（VAD）は下流の独立した `VADProcessor` が担当する**設計になっています。

---

## 2. STT の「前処理」としての発話区間判定（VAD）

### 2-1. VADProcessor → VADController → VADAnalyzer の三層構造

VAD はパイプライン上の独立したプロセッサ `VADProcessor` として実装されています。

`src/pipecat/processors/audio/vad_processor.py:27`

```python
class VADProcessor(FrameProcessor):
    """Processes audio frames through voice activity detection.
    - VADUserStartedSpeakingFrame: Pushed when speech begins.
    - VADUserStoppedSpeakingFrame: Pushed when speech ends.
    - UserSpeakingFrame: Pushed periodically while speech is detected.
    """
```

`VADProcessor` は内部に `VADController` を持ち、コントローラのイベント（`on_speech_started` / `on_speech_stopped` / `on_speech_activity`）に応じて対応する Frame をブロードキャストします。

`src/pipecat/processors/audio/vad_processor.py:69`（抜粋）

```python
@self._vad_controller.event_handler("on_speech_started")
async def on_speech_started(_controller):
    await self.broadcast_frame(
        VADUserStartedSpeakingFrame,
        start_secs=_controller._vad_analyzer.params.start_secs,
    )

@self._vad_controller.event_handler("on_speech_stopped")
async def on_speech_stopped(_controller):
    await self.broadcast_frame(
        VADUserStoppedSpeakingFrame,
        stop_secs=_controller._vad_analyzer.params.stop_secs,
    )
```

注目すべきは `process_frame()` での順序です。**フレームを先に下流へ流してから VAD 解析を行う**ことで、音声を遅延なく STT へ届けつつ、VAD 判定を後追いで実施しています。

`src/pipecat/processors/audio/vad_processor.py`（`process_frame` 抜粋）

```python
# Forward the frame first, then let VAD controller process. This ensures:
# 1. StartFrame reaches downstream before SpeechControlParamsFrame is broadcast
# 2. Audio flows through immediately while VAD detection happens after
await self.push_frame(frame, direction)
```

`VADController`（`src/pipecat/audio/vad/vad_controller.py`）は、`InputAudioRawFrame` を受け取って `VADAnalyzer.analyze_audio()` を呼び、状態遷移に応じてイベントを発火します。また、SPEAKING 中に音声が一定時間（既定 `audio_idle_timeout=1.0` 秒）来ない場合、強制的に発話停止イベントを出す「アイドル検出」も持ちます（マイクミュート等への対策）。

### 2-2. VADAnalyzer の状態機械（QUIET / STARTING / SPEAKING / STOPPING）

VAD の本体は `VADAnalyzer` 基底クラスです。設定は `VADParams`（Pydantic）で与えます。

`src/pipecat/audio/vad/vad_analyzer.py:46`

```python
class VADParams(BaseModel):
    confidence: float = VAD_CONFIDENCE   # 0.7  音声と判定する最小信頼度
    start_secs: float = VAD_START_SECS   # 0.2  発話開始を確定するまでの継続時間
    stop_secs:  float = VAD_STOP_SECS    # 0.2  発話終了を確定するまでの無音時間
    min_volume: float = VAD_MIN_VOLUME   # 0.6  音声と判定する最小音量
```

状態は 4 つです。

`src/pipecat/audio/vad/vad_analyzer.py:30`

```python
class VADState(Enum):
    QUIET = 1     # 無音
    STARTING = 2  # 発話が始まりかけている（QUIET からの遷移中）
    SPEAKING = 3  # 発話継続中（確定）
    STOPPING = 4  # 発話が終わりかけている（SPEAKING からの遷移中）
```

解析は `analyze_audio()` がエグゼキュータ上で `_run_analyzer()` を呼ぶ形で行われ、固定長チャンクごとに「信頼度 + 音量」の両方が閾値を超えているかで `speaking` を判定し、状態を遷移させます。

`src/pipecat/audio/vad/vad_analyzer.py:189`（抜粋・コメントは補足）

```python
while len(self._vad_buffer) >= num_required_bytes:
    audio_frames = self._vad_buffer[:num_required_bytes]
    self._vad_buffer = self._vad_buffer[num_required_bytes:]

    confidence = self.voice_confidence(audio_frames)   # 抽象メソッド（Silero等が実装）
    volume = self._get_smoothed_volume(audio_frames)   # 指数平滑した音量
    speaking = confidence >= self._params.confidence and volume >= self._params.min_volume

    if speaking:
        match self._vad_state:
            case VADState.QUIET:    self._vad_state = VADState.STARTING; self._vad_starting_count = 1
            case VADState.STARTING: self._vad_starting_count += 1
            case VADState.STOPPING: self._vad_state = VADState.SPEAKING; self._vad_stopping_count = 0
    else:
        match self._vad_state:
            case VADState.STARTING: self._vad_state = VADState.QUIET; self._vad_starting_count = 0
            case VADState.SPEAKING: self._vad_state = VADState.STOPPING; self._vad_stopping_count = 1
            case VADState.STOPPING: self._vad_stopping_count += 1

# start_secs / stop_secs ぶんの継続でようやく SPEAKING / QUIET を確定
if self._vad_state == VADState.STARTING and self._vad_starting_count >= self._vad_start_frames:
    self._vad_state = VADState.SPEAKING; self._vad_starting_count = 0
if self._vad_state == VADState.STOPPING and self._vad_stopping_count >= self._vad_stop_frames:
    self._vad_state = VADState.QUIET; self._vad_stopping_count = 0
```

`start_secs` / `stop_secs` は `set_params()` でフレーム数（`_vad_start_frames` / `_vad_stop_frames`）に換算されます（`vad_analyzer.py:149` 付近）。これにより「一瞬の物音」では SPEAKING にならず、「一瞬の無音（言いよどみ）」では QUIET に落ちない、というヒステリシス（チャタリング防止）が実現されます。

状態遷移を図にすると次の通りです。

```mermaid
stateDiagram-v2
    [*] --> QUIET
    QUIET --> STARTING: speaking 検知
    STARTING --> QUIET: speaking 途切れる
    STARTING --> SPEAKING: start_secs 継続<br/>→ on_speech_started<br/>VADUserStartedSpeakingFrame
    SPEAKING --> STOPPING: 無音検知
    STOPPING --> SPEAKING: 再び speaking
    STOPPING --> QUIET: stop_secs 継続<br/>→ on_speech_stopped<br/>VADUserStoppedSpeakingFrame
```

### 2-3. Silero VAD 実装（`voice_confidence`）

`confidence`（音声らしさ）の算出は `VADAnalyzer.voice_confidence()` を実装するサブクラスが担います。既定実装は Silero（ONNX）です。

`src/pipecat/audio/vad/silero.py`（抜粋）

```python
def num_frames_required(self) -> int:
    # サンプルレートに応じた解析チャンク長
    return 512 if self.sample_rate == 16000 else 256

def voice_confidence(self, buffer) -> float:
    audio_int16 = np.frombuffer(buffer, np.int16)
    # 16bit signed なので 32768 で割って float32 に正規化
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    new_confidence = self._model(audio_float32, self.sample_rate)[0]  # ONNXモデル推論
    ...
    return new_confidence
```

- 対応サンプルレートは **8kHz または 16kHz のみ**（`set_sample_rate()` で検証、それ以外は `ValueError`）。
- ONNX セッションは CPU でも動くよう構成（`force_onnx_cpu=True`、スレッド数 1）。
- モデルの内部状態は一定間隔（`_MODEL_RESET_STATES_TIME = 5.0` 秒）でリセットしてメモリ肥大を防止。

このほか `src/pipecat/audio/vad/` には `krisp_viva_vad.py` / `aic_vad.py` / `aic_quail_vad.py` など別実装の VADAnalyzer も用意されています。

---

## 3. STT 本体：`STTService` と 2 つの方式

VAD で発話区間を捉えたうえで、実際の音声認識は `STTService`（`src/pipecat/services/stt_service.py:47`）が行います。Pipecat の STT は大きく **2 方式**に分かれます。

| 方式 | 代表サービス | 音声の送り方 | 発話区間判定の場所 |
| --- | --- | --- | --- |
| **ストリーミング** | Deepgram, Google など | 音声を逐次サーバーへ送信 | 主に**サーバー側の VAD/エンドポインティング** |
| **セグメント（バッチ）** | Whisper など | 発話 1 区間ぶんをまとめて送信 | **クライアント側 VAD でゲート**（`SegmentedSTTService`） |

### 3-1. 共通の入口：`process_frame` / `process_audio_frame`

どちらの方式でも、音声フレーム（`AudioRawFrame`）は `process_frame()` で受け取られ、`process_audio_frame()` を経て `run_stt()` に渡されます。

`src/pipecat/services/stt_service.py`（`process_frame` 抜粋）

```python
elif isinstance(frame, AudioRawFrame):
    await self.process_audio_frame(frame, direction)
    if self._audio_passthrough:
        await self.push_frame(frame, direction)   # 下流（録音など）にも音声を流す
elif isinstance(frame, VADUserStartedSpeakingFrame):
    await self._handle_vad_user_started_speaking(frame)
    await self.push_frame(frame, direction)
elif isinstance(frame, VADUserStoppedSpeakingFrame):
    await self._handle_vad_user_stopped_speaking(frame)
    await self.push_frame(frame, direction)
```

`process_audio_frame()` は、再接続中ならバッファへ退避、ミュート中なら破棄、それ以外は `run_stt()` へ渡します。

`src/pipecat/services/stt_service.py:349`（抜粋）

```python
async def process_audio_frame(self, frame: AudioRawFrame, direction: FrameDirection):
    if self._reconnecting:
        self._reconnect_audio_buffer.append((frame, direction)); return  # 再接続中は退避
    if self._muted:
        return                                                            # STTMuteFrameでミュート中は破棄
    self._last_audio_time = time.monotonic()
    # UserAudioRawFrame は user_id を持つ（Daily/LiveKit 等）
    if hasattr(frame, "user_id"):
        self._user_id = frame.user_id
    else:
        self._user_id = ""
    if not frame.audio:
        return
    await self.process_generator(self.run_stt(frame.audio))   # ← 実認識へ
```

実際の認識ロジックは抽象メソッド `run_stt()` で、各サービスが実装します。

`src/pipecat/services/stt_service.py:282`

```python
async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
    """Run speech-to-text on the provided audio data."""
    pass
```

### 3-2. STT が VAD フレームをどう使うか（TTFB タイムアウトなど）

基底 `STTService` 自体も VAD フレームを受けて挙動を変えます。`VADUserStartedSpeakingFrame` で「ユーザー発話中」フラグを立て、`VADUserStoppedSpeakingFrame` で「最終文字起こしを待つタイムアウト（TTFB タイムアウト、既定 2.0 秒）」を開始します。

- `_handle_vad_user_started_speaking()`：`_user_speaking = True`、発話中は再接続を抑止（`_can_reconnect = False`）。
- `_handle_vad_user_stopped_speaking()`：`_user_speaking = False`、発話終了時刻を記録し、`stt_ttfb_timeout` 内に最終文字起こしが来るのを待つタスクを起動。

これにより、ストリーミング STT でも「発話の切れ目」を VAD から教えてもらい、メトリクスやファイナライズに利用できます。

---

## 4. STT「内部」の発話区間判定・前処理

### 4-1. セグメント方式：`SegmentedSTTService`（VAD でゲート + 1 秒ルックアヘッド）

Whisper のように「1 発話ぶんをまとめて」認識するサービスは `SegmentedSTTService` を継承します。ここでは **VAD が発話区間判定の主役**になります。

`src/pipecat/services/stt_service.py:704`

```python
class SegmentedSTTService(STTService):
    ...
    self._audio_buffer = bytearray()
    self._audio_buffer_size_1s = 0
    ...
    self._audio_buffer_size_1s = self.sample_rate * 2   # 16bit=2byte ⇒ 1秒ぶんのバイト数
```

音声は常時バッファに溜め続けますが、**ユーザーが話していない間はバッファを「直近 1 秒」に切り詰めます**。これは VAD の検出遅延（`start_secs` ぶん）を補う「ルックアヘッド（先読み）」です。

`src/pipecat/services/stt_service.py:782`（`process_audio_frame` 抜粋）

```python
self._audio_buffer += frame.audio
# 発話していない間は、直近1秒だけ残してそれ以前を捨てる（VAD遅延の先読みぶん）
if not self._user_speaking and len(self._audio_buffer) > self._audio_buffer_size_1s:
    discarded = len(self._audio_buffer) - self._audio_buffer_size_1s
    self._audio_buffer = self._audio_buffer[discarded:]
```

そして `VADUserStoppedSpeakingFrame`（=発話終了）を受け取った時点で、溜まった音声を WAV に包んで `run_stt()` に一括投入し、バッファをクリアします。

`src/pipecat/services/stt_service.py:765`（抜粋）

```python
async def _handle_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
    content = io.BytesIO()
    wav = wave.open(content, "wb")
    wav.setsampwidth(2); wav.setnchannels(1); wav.setframerate(self.sample_rate)
    wav.writeframes(self._audio_buffer)   # 溜めた1区間ぶんの音声
    wav.close()
    content.seek(0)
    self._audio_buffer.clear()
    async for f in self.run_stt(content.read()):   # 区間をまとめて認識
        await self.push_frame(f)
```

セグメント方式では区間全体を処理済みなので、出力 `TranscriptionFrame` は基本的に `finalized=True` 扱いになります。

実例として Whisper（`src/pipecat/services/whisper/stt.py`）は `SegmentedSTTService` を継承し、`run_stt()` で 16bit PCM → float32 変換 → `model.transcribe()` をバックグラウンドスレッドで実行し、`no_speech_prob`（無音確率）でセグメントを足切りしてから 1 つの `TranscriptionFrame` を生成します。**Whisper 自体にはサーバー VAD/エンドポインティングは無く**、発話区間の切り出しはすべて `SegmentedSTTService` 層（=Pipecat の VAD）が担っています。

セグメント方式のフロー：

```mermaid
sequenceDiagram
    participant VAD as VADProcessor
    participant STT as SegmentedSTTService
    participant ASR as run_stt (Whisper等)
    Note over STT: 音声を常時バッファ<br/>(無音中は直近1秒に切詰)
    VAD->>STT: VADUserStartedSpeakingFrame
    Note over STT: _user_speaking = True<br/>以降バッファを溜め続ける
    VAD->>STT: (音声フレーム多数)
    VAD->>STT: VADUserStoppedSpeakingFrame
    STT->>STT: バッファをWAV化 + clear
    STT->>ASR: run_stt(wav_bytes)
    ASR-->>STT: テキスト
    STT-->>STT: TranscriptionFrame(finalized=True)
```

### 4-2. ストリーミング方式：`DeepgramSTTService`（サーバー側 VAD/エンドポインティング）

ストリーミング系（`WebsocketSTTService` 経由）は、音声を逐次 WebSocket でサーバーへ送り、**発話区間判定はサーバー側のエンドポインティングに委ねる**のが基本です。Deepgram の `run_stt()` は音声を送るだけで、結果はコールバックで非同期に届きます。

`src/pipecat/services/deepgram/stt.py`（`run_stt` 抜粋）

```python
async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
    if self._connection:
        await self._connection.send_media(audio)   # 逐次送信するだけ
    yield None
```

Deepgram 側の発話区間判定パラメータには次のものがあります（`deepgram/stt.py` の設定）。

- `endpointing`：無音何 ms で発話終端とみなすか（`False` で無効化）
- `utterance_end_ms`：発話終了イベント `UtteranceEnd` を出すまでの無音時間
- `interim_results`：途中経過（interim）を返すか
- `smart_format`：整形

受信結果は、`is_final` に応じて `TranscriptionFrame`（確定）または `InterimTranscriptionFrame`（途中経過）として push されます。さらに Pipecat 側の VAD が `VADUserStoppedSpeakingFrame` を出すと、Deepgram に `Finalize` を送って最後の確定結果を引き出し（`request_finalize()` → サーバー応答の `from_finalize=True` で `confirm_finalize()`）、その `TranscriptionFrame` を `finalized=True` にします。アイドル切断対策として `KeepAlive` を 5 秒ごとに送る仕組みもあります。

ストリーミング方式のフロー：

```mermaid
sequenceDiagram
    participant VAD as VADProcessor
    participant STT as DeepgramSTTService
    participant WS as Deepgram (server)
    VAD->>STT: 音声フレーム
    STT->>WS: send_media(audio)  ※逐次
    WS-->>STT: interim (is_final=False) → InterimTranscriptionFrame
    WS-->>STT: final (is_final=True)   → TranscriptionFrame
    VAD->>STT: VADUserStoppedSpeakingFrame
    STT->>WS: Finalize
    WS-->>STT: from_finalize=True → TranscriptionFrame(finalized=True)
```

> つまり「STT 内部の発話区間判定」は方式によって担い手が異なります。
> - **セグメント方式**：判定は Pipecat の VAD（`SegmentedSTTService` がゲート）。STT 自体は受け取った区間を認識するだけ。
> - **ストリーミング方式**：STT サーバー（Deepgram など）が自前の VAD/エンドポインティングを持ち、Pipecat の VAD は「終端の合図（Finalize）」やターン管理の補助に使われる。

---

## 5. VAD/STT の結果を「ユーザーのターン」に統合する

VAD と STT の出力を最終的に「ユーザーが話し始めた/話し終えた」へ確定するのが `UserTurnProcessor`（`src/pipecat/turns/user_turn_processor.py`）と `UserTurnController`（`src/pipecat/turns/user_turn_controller.py`）、および各種ストラテジ（`src/pipecat/turns/user_start/`, `user_stop/`）です。

既定のストラテジ（`src/pipecat/turns/user_turn_strategies.py:27`）：

```python
def default_user_turn_start_strategies():
    # VADでの開始検知をメインに、STT結果での開始検知をフォールバックに
    return [VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()]

def default_user_turn_stop_strategies():
    # 既定は機械学習ベースのSmart Turnでターン完了を判定
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    return [TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
```

- **開始（start）**：`VADUserTurnStartStrategy` が `VADUserStartedSpeakingFrame` を受けて `UserStartedSpeakingFrame` を発行（割り込みのトリガにもなる）。VAD が拾えないほど小声でも、`TranscriptionUserTurnStartStrategy` が STT の文字起こしを受けて開始をフォールバック検知します。

  `src/pipecat/turns/user_start/vad_user_turn_start_strategy.py`（抜粋）
  ```python
  if isinstance(frame, VADUserStartedSpeakingFrame):
      await self.trigger_user_turn_started()
      return ProcessFrameResult.STOP
  ```

- **終了（stop）**：`TurnAnalyzerUserTurnStopStrategy` が `VADUserStoppedSpeakingFrame` を起点に、機械学習モデルでの「会話ターン完了」判定と、文字起こしの確定（`finalized`）/STT タイムアウトを総合して `UserStoppedSpeakingFrame` を確定します。単純なタイムアウト方式（`SpeechTimeoutUserTurnStopStrategy`）も選択できます。

最終的なフレームの流れ：

```mermaid
flowchart TD
    A[VADUserStartedSpeakingFrame] --> B[VADUserTurnStartStrategy]
    B --> C[UserStartedSpeakingFrame<br/>＝STTをゲート・割り込み発火]
    C --> D[STTService → TranscriptionFrame]
    E[VADUserStoppedSpeakingFrame] --> F[TurnAnalyzerUserTurnStopStrategy]
    D --> F
    F -->|ターン完了 + 文字起こし確定/タイムアウト| G[UserStoppedSpeakingFrame<br/>＝ユーザーターン終了→ボットのターンへ]
```

---

## 6. まとめ

- **音声の入口**（`BaseInputTransport`）は VAD を持たず、フィルタ・空フレーム除去・パススルーのみを行う軽い前処理に徹する（`src/pipecat/transports/base_input.py:170,235`）。
- **発話区間判定（VAD）は独立プロセッサ**として STT の前段に置かれる：`VADProcessor` → `VADController` → `VADAnalyzer`。`VADAnalyzer` は `confidence`（Silero 等の音声らしさ）+ `min_volume`（音量）の両条件と `start_secs`/`stop_secs` のヒステリシスを持つ 4 状態の状態機械で、`VADUserStartedSpeakingFrame` / `VADUserStoppedSpeakingFrame` を発行する（`src/pipecat/audio/vad/vad_analyzer.py:30,46,189`、`src/pipecat/audio/vad/silero.py`、`src/pipecat/processors/audio/vad_processor.py:27`）。
- **STT 本体**（`STTService`）は 2 方式：
  - **セグメント方式**（Whisper 等、`SegmentedSTTService`）は **Pipecat の VAD で発話区間をゲート**し、無音中は直近 1 秒だけ残すルックアヘッドを行い、`VADUserStoppedSpeakingFrame` で 1 区間をまとめて認識する（`src/pipecat/services/stt_service.py:704,765,782`）。
  - **ストリーミング方式**（Deepgram 等）は音声を逐次サーバーへ送り、**発話区間判定はサーバー側 VAD/エンドポインティング**が担当。Pipecat の VAD は終端の `Finalize` 合図やターン管理に使う（`src/pipecat/services/deepgram/stt.py`）。
- **ターン管理**（`UserTurnProcessor` + ストラテジ）が VAD と STT の結果を統合し、最終的な `UserStartedSpeakingFrame` / `UserStoppedSpeakingFrame` を確定する（`src/pipecat/turns/`）。

### 参照ファイル一覧

| ファイル | 役割 |
| --- | --- |
| `src/pipecat/transports/base_input.py` | 音声入力の入口、フィルタ/パススルー |
| `src/pipecat/processors/audio/vad_processor.py` | VAD プロセッサ（VAD フレーム発行） |
| `src/pipecat/audio/vad/vad_controller.py` | VAD コントローラ（状態→イベント、アイドル検出） |
| `src/pipecat/audio/vad/vad_analyzer.py` | VAD 状態機械・パラメータ（VADParams/VADState） |
| `src/pipecat/audio/vad/silero.py` | Silero(ONNX) による voice_confidence 実装 |
| `src/pipecat/services/stt_service.py` | STTService 基底 / SegmentedSTTService / WebsocketSTTService |
| `src/pipecat/services/deepgram/stt.py` | ストリーミング STT 実装例（サーバー側 VAD） |
| `src/pipecat/services/whisper/stt.py` | セグメント STT 実装例 |
| `src/pipecat/turns/user_turn_processor.py` ほか `turns/` | ユーザーターン管理（VAD/STT 統合） |
| `src/pipecat/frames/frames.py` | 各種 Frame 定義 |
