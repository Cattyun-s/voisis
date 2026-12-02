# Escucha el micrófono, detecta voz (Silero) y fin de turno (Smart Turn)
# y publica el audio de cada intervención para que lo transcriba whisper_Node
 
import sys
import time
import queue
import threading
import traceback
from collections import deque
 
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
 
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from std_msgs.msg import String, Bool, Int32
 
from .Conversation_state import ConversationState
from voisis_interfaces.msg import AudioRequest, TextRequest
 
sys.path.append("/home/voice_ws/src/smart-turn")
import inference
from record_and_predict import SileroVAD, ensure_model
 
 
class smart_node(Node):
 
    def __init__(self):
        super().__init__("smart_vad")
        self.get_logger().info("Iniciando SmartVAD...")
 
        # CONFIGURACION DE AUDIO
        self.RATE = 16000
        self.CHUNK = 160                  # 10 ms
        self.DTYPE = np.int16
 
        # PARAMETROS AJUSTABLES (ros2 launch ... o ros2 param set)
        # mic_channel: canal del ReSpeaker que se usa. Mira el log
        #   "canales:" mientras el robot habla y elige el de MENOR eco.
        # barge_in_rms: volumen minimo para aceptar una interrupcion
        #   mientras el robot habla. Mira "máx" en el log durante SPEAKING:
        #   tiene que quedar por encima del eco del robot.
        self.declare_parameter("mic_channel", 0)
        self.declare_parameter("barge_in_rms", 1000.0)
        self.MIC_CHANNEL = int(self.get_parameter("mic_channel").value)
        self.BARGE_IN_RMS = float(self.get_parameter("barge_in_rms").value)
 
        # ESTADO
        # antes de abrir el microfono: el callback de audio puede
        # ejecutarse apenas arranca el stream y usa self.state
        self.interaction_id = 0
        self.state = ConversationState.IDLE
        self.robot_speaking = False
 
        # MICROFONO
        try:
            self.DEVICE = self.find_respeaker(retries=10, wait_s=1.0)
            device_info = sd.query_devices(self.DEVICE)
            self.CHANNELS = int(device_info["max_input_channels"])
            self.get_logger().info(
                f"ReSpeaker encontrado en dispositivo {self.DEVICE}: "
                f"'{device_info['name']}', canales de entrada={self.CHANNELS}")
        except Exception as e:
            self.get_logger().error(f"Error crítico al buscar ReSpeaker: {e}")
            self.get_logger().warn("Intentando fallback al dispositivo de entrada por defecto...")
            self.DEVICE = None
            self.CHANNELS = 1
 
        if self.MIC_CHANNEL >= self.CHANNELS:
            self.get_logger().warning(
                f"mic_channel={self.MIC_CHANNEL} no existe ({self.CHANNELS} canales): se usa 0")
            self.MIC_CHANNEL = 0
        self.get_logger().info(
            f"Canal de micrófono: {self.MIC_CHANNEL} | barge_in_rms: {self.BARGE_IN_RMS:.0f}")
 
        # DIAGNOSTICO (una linea por segundo)
        self.last_aec_log = 0.0
        self.ch_energy = np.zeros(self.CHANNELS)
        self.ch_frames = 0
        self.max_chunk_rms = 0.0
 
        # PARAMETROS DEL VAD
        self.VAD_THRESHOLD = 0.4
        self.VAD_THRESHOLD_SPEAKING = 0.75
        self.last_prob = 0.0
 
        # silencio necesario para considerar que termino una intervencion
        self.STOP_MS = 700
        self.STOP_CHUNKS = int((self.STOP_MS / 1000) * self.RATE / self.CHUNK)
 
        # VOZ MINIMA
        # se cuenta solo la voz real (no el pre-buffer ni el silencio final).
        # Antes se pedia 1 s de audio total, pero 300 ms de pre-buffer +
        # 700 ms de silencio ya suman 1 s: cualquier ruido pasaba.
        self.MIN_SPEECH_MS = 300
 
        # INTERRUPCION (BARGE-IN)
        # mientras el robot habla, el micro capta su propia voz (eco).
        # Para cortarlo hay que hablar FUERTE (>= BARGE_IN_RMS) y SOSTENIDO
        # (BARGE_IN_MS de voz). Lo demas se ignora.
        self.BARGE_IN_MS = 300
        self.BARGE_IN_CHUNKS = int((self.BARGE_IN_MS / 1000) * self.RATE / self.CHUNK)
        self.barge_counter = 0
 
        # acumulador para Silero VAD (bloques de 512 muestras)
        self.vad_accum_buffer = np.array([], dtype=np.float32)
 
        # ESTADO INTERNO
        self.speech_detected = False
        self.silence_counter = 0
        self.voiced_chunks = 0
        self.segment_has_prefix = False
 
        # audio anterior al inicio de voz (cubre tambien los BARGE_IN_MS
        # que se esperan antes de confirmar una interrupcion)
        self.pre_audio_buffer = deque(maxlen=int(self.RATE * 0.6 / self.CHUNK))
 
        # toda la intervencion
        self.audio_buffer = deque()
 
        # cola para Endpoint Prediction
        self.audio_queue = queue.Queue(maxsize=2)
 
        # ENDPOINT (Smart Turn): ¿termino la persona su turno?
        self.ENDPOINT_MIN_PROB = 0.6
 
        # si el endpoint dice "incompleto" NO se tira el audio, se guarda y:
        #  - si la persona sigue hablando, se pega delante de lo nuevo
        #  - si no habla en INCOMPLETE_WAIT_S, se envia igual
        self.INCOMPLETE_WAIT_S = 1.0
        self.pending_lock = threading.Lock()
        self.pending_audio = None
        self.pending_id = 0
        self.pending_deadline = 0.0
 
        # SILERO
        self.get_logger().info("Cargando Silero VAD...")
        self.vad = SileroVAD(ensure_model())
 
        # ===== ROS =====
 
        self.audio_publisher = self.create_publisher(
            AudioRequest,
            "hearing_smart",
            10)
 
        self.warn_publisher = self.create_publisher(
            String,
            "Stop_BP",
            10)
 
        self.prompt_publisher = self.create_publisher(
            TextRequest,
            "BERT_prompt",
            10)
 
        # CurrentConversation ahora lo publica whisper_Node, SOLO cuando la
        # transcripcion es valida. Asi un ruido ya no cancela la respuesta.
        # Aqui se usa solo para el chequeo de presencia.
        self.current_conversation = self.create_publisher(
            Int32,
            "CurrentConversation",
            10)
 
        self.robot_subscription = self.create_subscription(
            Bool,
            "RobotSpeaking",
            self.robot_callback,
            10)
 
        # TIMERS
        self.waiting_since = None
        self.first_interaction_timeout = 60.0
        self.idle_timer = self.create_timer(1.0, self.check_first_interaction)
        self.pending_timer = self.create_timer(0.1, self.check_pending)
 
        # HILO ENDPOINT PREDICTION
        self.worker = threading.Thread(target=self.endpoint_worker, daemon=True)
        self.worker.start()
 
        # STREAM DE AUDIO
        self.stream = None
        self.stream = sd.InputStream(
            device=self.DEVICE,
            samplerate=self.RATE,
            channels=self.CHANNELS,
            dtype=self.DTYPE,
            blocksize=self.CHUNK,
            callback=self.microfono_callback,
        )
        self.stream.start()
 
        self.get_logger().info("SmartVAD listo.")
 
    # ===== BUSQUEDA DEL MICROFONO =====
 
    def find_respeaker(self, retries=10, wait_s=1.0):
 
        # busca el ReSpeaker COMO ENTRADA (max_input_channels > 0)
        # si aparece con 0 canales, normalmente otro proceso lo tiene abierto
        # (p. ej. un nodo de una ejecucion anterior que no murio):
        # se reintenta unos segundos refrescando la lista de PortAudio
 
        keywords = ("respeaker", "xvf3800", "c16k6ch")
 
        for attempt in range(1, retries + 1):
            devices = sd.query_devices()
            matches = []
            for i, dev in enumerate(devices):
                if any(k in dev["name"].lower() for k in keywords):
                    matches.append((i, dev["name"], dev["max_input_channels"]))
                    if dev["max_input_channels"] > 0:
                        return i
 
            if not matches:
                break  # no esta conectado: no vale la pena reintentar
 
            self.get_logger().warning(
                f"[{attempt}/{retries}] ReSpeaker visible pero sin canales de entrada: "
                f"{matches}. ¿Otro proceso lo tiene abierto? Reintentando...")
            time.sleep(wait_s)
            # refrescar la lista de dispositivos de PortAudio
            sd._terminate()
            sd._initialize()
 
        self.get_logger().error(
            "Dispositivos de entrada visibles: "
            + ", ".join(f"[{i}] {d['name']} ({d['max_input_channels']}ch)"
                        for i, d in enumerate(sd.query_devices())
                        if d["max_input_channels"] > 0))
        raise RuntimeError("No se encontró el ReSpeaker Flex XVF3800 como entrada")
 
    # ===== CALLBACKS ROS =====
 
    def robot_callback(self, msg):
        self.robot_speaking = msg.data
        self.barge_counter = 0
 
        if msg.data:
            self.state = ConversationState.SPEAKING
        else:
            # si el usuario ya esta hablando (interrumpio), no pisar LISTENING
            if self.speech_detected:
                return
            self.waiting_since = time.time()
            self.state = ConversationState.WAITING_REPLY
 
    def check_first_interaction(self):
        if self.state != ConversationState.WAITING_REPLY:
            return
        if self.waiting_since is None:
            return
        if time.time() - self.waiting_since < self.first_interaction_timeout:
            return
 
        self.state = ConversationState.CHECKING_PRESENCE
        self.waiting_since = None
 
        # se publica la conversacion actual para que Omni no descarte la pregunta
        current_msg = Int32()
        current_msg.data = self.interaction_id
        self.current_conversation.publish(current_msg)
 
        msg = TextRequest()
        msg.conversation_id = self.interaction_id
        msg.text = "[CHECK_PRESENCE]"
        self.prompt_publisher.publish(msg)
        self.get_logger().info(
            "El usuario lleva un minuto sin responder. Pregunta únicamente si sigue ahí")
 
    # ===== CALLBACK DEL MICROFONO =====
 
    def microfono_callback(self, indata, frames, time_info, status):
        if status:
            self.get_logger().warning(f"Status micrófono: {status}")
 
        # energia por canal (diagnostico para elegir el canal con menos eco)
        self.ch_energy += np.sum(indata.astype(np.float64) ** 2, axis=0)
        self.ch_frames += frames
 
        cleaned_int16 = indata[:, self.MIC_CHANNEL].copy()
        waveform_float = cleaned_int16.astype(np.float32) / 32768.0
        chunk_rms = float(np.sqrt(np.mean(cleaned_int16.astype(np.float32) ** 2)))
        self.max_chunk_rms = max(self.max_chunk_rms, chunk_rms)
 
        self.log_diagnostics()
 
        # acumular muestras para Silero VAD (bloques de 512)
        self.vad_accum_buffer = np.concatenate((self.vad_accum_buffer, waveform_float))
        while len(self.vad_accum_buffer) >= 512:
            vad_chunk = self.vad_accum_buffer[:512]
            self.vad_accum_buffer = self.vad_accum_buffer[512:]
            self.last_prob = self.vad.prob(vad_chunk)
        speech_probability = self.last_prob
 
        audio_bytes = cleaned_int16.tobytes()
        self.pre_audio_buffer.append(audio_bytes)
 
        threshold = (
            self.VAD_THRESHOLD_SPEAKING
            if self.state == ConversationState.SPEAKING
            else self.VAD_THRESHOLD
        )
        is_voice = speech_probability > threshold
 
        # ROBOT HABLANDO: ¿es una interrupcion real o su propio eco?
        if self.state == ConversationState.SPEAKING and not self.speech_detected:
            if is_voice and chunk_rms >= self.BARGE_IN_RMS:
                self.barge_counter += 1
            else:
                self.barge_counter = max(0, self.barge_counter - 1)
 
            if self.barge_counter < self.BARGE_IN_CHUNKS:
                return  # eco del robot o ruido: se ignora
 
            self.barge_counter = 0
            self.get_logger().info(f"Usuario interrumpió al robot (RMS {chunk_rms:.0f})")
            msg1 = String()
            msg1.data = "Stop"
            self.warn_publisher.publish(msg1)
 
            self.state = ConversationState.LISTENING
            self.waiting_since = None
            self.start_segment()
            self.voiced_chunks = self.BARGE_IN_CHUNKS
            return
 
        # HAY VOZ
        if is_voice:
            self.waiting_since = None
            if self.state in (
                ConversationState.IDLE,
                ConversationState.WAITING_REPLY,
                ConversationState.CHECKING_PRESENCE,
            ):
                self.state = ConversationState.LISTENING
 
            if not self.speech_detected:
                self.start_segment()
            else:
                self.audio_buffer.append(audio_bytes)
 
            self.silence_counter = 0
            self.voiced_chunks += 1
            return
 
        # NO HAY VOZ
        if self.speech_detected:
            self.audio_buffer.append(audio_bytes)
            self.silence_counter += 1
            if self.silence_counter >= self.STOP_CHUNKS:
                self.end_segment()
 
    def log_diagnostics(self):
 
        # una linea por segundo: RMS medio del canal usado y maximo por bloque.
        # Mientras el robot habla se muestran todos los canales: el de menor
        # valor es el que mejor cancela el eco (usalo como mic_channel).
 
        now = time.monotonic()
        if now - self.last_aec_log < 1.0:
            return
 
        ch_rms = np.sqrt(self.ch_energy / max(1, self.ch_frames))
        extra = ""
        if self.state == ConversationState.SPEAKING:
            extra = " | canales: " + " ".join(f"{i}:{r:.0f}" for i, r in enumerate(ch_rms))
        self.get_logger().info(
            f"Mic RMS: {ch_rms[self.MIC_CHANNEL]:.1f} (máx {self.max_chunk_rms:.0f}) "
            f"| State: {self.state}{extra}")
 
        self.ch_energy[:] = 0.0
        self.ch_frames = 0
        self.max_chunk_rms = 0.0
        self.last_aec_log = now
 
    # ===== SEGMENTOS DE VOZ =====
 
    def start_segment(self):
 
        # empieza una intervencion con el audio previo (pre-buffer)
        # si lo anterior quedo "incompleto", se une con esto
 
        self.audio_buffer.clear()
        self.segment_has_prefix = False
        prefix = self.take_pending()
        if prefix:
            self.get_logger().info("Continúa la frase anterior: se unen los audios")
            self.audio_buffer.append(prefix)
            self.segment_has_prefix = True
        self.audio_buffer.extend(self.pre_audio_buffer)
 
        self.speech_detected = True
        self.silence_counter = 0
        self.voiced_chunks = 0
 
    def end_segment(self):
 
        # termino una intervencion (STOP_MS de silencio)
 
        msg2 = String()
        msg2.data = "Go"
        self.warn_publisher.publish(msg2)
 
        # por si el endpoint marco "incompleto" lo anterior mientras
        # esta parte ya se estaba grabando
        late_prefix = self.take_pending()
        if late_prefix:
            self.audio_buffer.appendleft(late_prefix)
            self.segment_has_prefix = True
 
        full_audio = b"".join(self.audio_buffer)
        voiced_ms = self.voiced_chunks * self.CHUNK * 1000 / self.RATE
 
        if voiced_ms >= self.MIN_SPEECH_MS or self.segment_has_prefix:
            self.state = ConversationState.THINKING
            self.waiting_since = time.time()
            try:
                self.interaction_id += 1
                current = self.interaction_id
                self.audio_queue.put_nowait((full_audio, current))
            except queue.Full:
                self.state = ConversationState.IDLE
                self.get_logger().warning("Endpoint ocupado. Audio descartado.")
        else:
            self.get_logger().info(
                f"Intervención descartada: solo {voiced_ms:.0f} ms de voz "
                f"(mínimo {self.MIN_SPEECH_MS} ms)")
            if self.robot_speaking:
                self.state = ConversationState.SPEAKING
            else:
                self.state = ConversationState.WAITING_REPLY
                self.waiting_since = time.time()
 
        self.reset_buffers()
 
    # ===== HILO ENDPOINT PREDICTION =====
 
    def endpoint_worker(self):
        while rclpy.ok():
            try:
                full_audio, current = self.audio_queue.get(timeout=1)
            except queue.Empty:
                continue
            try:
                waveform = (
                    np.frombuffer(full_audio, dtype=self.DTYPE).astype(np.float32) / 32768.0
                )
                prediction = inference.predict_endpoint(waveform)
                complete = (prediction["prediction"] == 1
                            and prediction["probability"] >= self.ENDPOINT_MIN_PROB)
                if complete:
                    self.publish_audio(full_audio, current)
                    continue
 
                # incompleto: guardar y esperar a ver si sigue hablando
                with self.pending_lock:
                    self.pending_audio = full_audio
                    self.pending_id = current
                    self.pending_deadline = time.monotonic() + self.INCOMPLETE_WAIT_S
                self.get_logger().info(
                    f"Endpoint: intervención {current} incompleta "
                    f"(p={prediction['probability']:.2f}); esperando {self.INCOMPLETE_WAIT_S}s")
            except Exception:
                self.get_logger().error(traceback.format_exc())
 
    # ===== AUDIO INCOMPLETO PENDIENTE =====
 
    def take_pending(self):
 
        # saca el audio incompleto pendiente (o None)
 
        with self.pending_lock:
            audio, self.pending_audio = self.pending_audio, None
            return audio
 
    def check_pending(self):
 
        # si la persona no siguio hablando, se envia lo incompleto igual
 
        with self.pending_lock:
            if self.pending_audio is None or time.monotonic() < self.pending_deadline:
                return
            if self.speech_detected:
                return  # esta hablando: se pegara al segmento actual
            audio, current = self.pending_audio, self.pending_id
            self.pending_audio = None
        self.get_logger().info(f"No siguió hablando: se envía la intervención {current} igual")
        self.publish_audio(audio, current)
 
    # ===== PUBLICAR AUDIO =====
 
    def publish_audio(self, full_audio, current):
 
        # solo publica el audio. CurrentConversation lo publica whisper_Node
        # cuando la transcripcion es valida (un ruido no corta al robot)
 
        filename = f"/tmp/audio_{time.time_ns()}.wav"
        samples = np.frombuffer(full_audio, dtype=self.DTYPE)
        wavfile.write(filename, self.RATE, samples)
 
        msg = AudioRequest()
        msg.conversation_id = current
        msg.audio_path = filename
        self.audio_publisher.publish(msg)
 
    def reset_buffers(self):
        self.audio_buffer.clear()
        self.speech_detected = False
        self.silence_counter = 0
        self.voiced_chunks = 0
        self.segment_has_prefix = False
 
    # ===== CIERRE =====
 
    def destroy_node(self):
 
        # libera el microfono siempre, aunque rclpy ya este apagado
 
        self.get_logger().info("Cerrando SmartVAD...")
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        super().destroy_node()
 
 
def main(args=None):
    rclpy.init(args=args)
    node = smart_node()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
 
 
if __name__ == '__main__':
    main()
 