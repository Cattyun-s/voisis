# Recibe las frases del LLM (BERT_response), las convierte en voz con
# OmniVoice y las reproduce por el parlante del ReSpeaker.
# El audio TIENE que salir por el ReSpeaker: es la referencia que usa su
# cancelacion de eco. Si sale por otro parlante, el micro escucha al robot.
 
import re
import time
import queue
import threading
 
import numpy as np
import sounddevice as sd
import torch
from scipy.signal import resample_poly
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from std_msgs.msg import String, Bool, Int32
from voisis_interfaces.msg import LLMResponse
from omnivoice import OmniVoice
 
 
class OmniVoice_Node(Node):
 
    # ARQUITECTURA
    # - los callbacks de ROS NO bloquean: solo encolan texto o cambian flags,
    #   asi "Stop" se procesa al instante aunque el robot este hablando
    # - hilo de generacion: texto -> audio (OmniVoice en GPU)
    # - hilo de reproduccion: audio -> parlante
    #   mientras suena una frase, ya se esta generando la siguiente
 
    def __init__(self):
        super().__init__('omni_tts_node')
 
        # PARAMETROS
        # output_device: nombre (o parte del nombre) de la salida a usar.
        #   Vacio = buscar el ReSpeaker automaticamente.
        # allow_system_output: si no aparece el ReSpeaker, ¿usar el parlante
        #   por defecto del sistema? Por defecto NO: sin el parlante del
        #   ReSpeaker no funciona la cancelacion de eco.
        self.declare_parameter("output_device", "")
        self.declare_parameter("allow_system_output", False)
        self.OUTPUT_DEVICE = str(self.get_parameter("output_device").value)
        self.ALLOW_SYSTEM_OUTPUT = bool(self.get_parameter("allow_system_output").value)
 
        # ===== MODELO =====
 
        self.model_name = "k2-fsa/OmniVoice"
        self.get_logger().info(f"Cargando OmniVoice: {self.model_name}")
        self.voice = OmniVoice.from_pretrained(
            self.model_name,
            device_map="cuda",
            dtype=torch.float16,
        )
        self.get_logger().info("OmniVoice cargado correctamente")
 
        self.sample_rate = 24000      # salida de OmniVoice
        self.out_rate = 16000         # salida al ReSpeaker
        self.blocksize = 512          # 32 ms a 16 kHz -> latencia maxima de corte
        self.voice_instruct = "male, very low pitch"
 
        # ===== PARLANTE =====
 
        self.device_id = self.find_output_device(retries=10, wait_s=1.0)
        info = sd.query_devices(self.device_id)
        self.out_channels = max(1, min(info["max_output_channels"], 2))
        self.get_logger().info(
            f"Salida de audio: [{self.device_id}] '{info['name']}', canales={self.out_channels}")
 
        # ESTADO COMPARTIDO ENTRE HILOS
        self.current_conversation = 0
        self.stop_event = threading.Event()
        self.shutdown_event = threading.Event()
        self.text_queue = queue.Queue()    # (conversation_id, texto)
        self.audio_queue = queue.Queue()   # (conversation_id, texto, audio_16k)
        self.generating = False
        self.speaking = False
        self.speaking_lock = threading.Lock()
 
        # tiempo sin nada que decir antes de publicar RobotSpeaking=False
        # (evita que el VAD vea "False" en el hueco entre dos frases)
        self.idle_grace = 0.5
 
        # ===== ROS =====
 
        self.RobotSpeaking = self.create_publisher(
            Bool,
            'RobotSpeaking',
            10)
 
        # frases que terminaron de sonar completas (el LLM lo usa para saber
        # que alcanzo a decir el robot antes de una interrupcion)
        self.spoken_pub = self.create_publisher(
            LLMResponse,
            'TTS_spoken',
            10)
 
        self.BERT_subscription = self.create_subscription(
            LLMResponse,
            'BERT_response',
            self.listener_callback,
            10)
 
        self.stop_subscription = self.create_subscription(
            String,
            'Stop_BP',
            self.talk_callback,
            10)
 
        self.current_subscription = self.create_subscription(
            Int32,
            'CurrentConversation',
            self.current_callback,
            10)
 
        # HILOS DE TRABAJO
        self.gen_thread = threading.Thread(target=self.generation_loop, daemon=True)
        self.play_thread = threading.Thread(target=self.playback_loop, daemon=True)
        self.gen_thread.start()
        self.play_thread.start()
 
    # ===== BUSQUEDA DEL PARLANTE =====
 
    def find_output_device(self, retries=10, wait_s=1.0):
 
        # busca la salida del ReSpeaker (max_output_channels > 0)
        # al lanzar, el VAD y este nodo consultan los dispositivos a la vez
        # y uno puede ver el ReSpeaker "ocupado" (0 canales) por un instante:
        # se reintenta refrescando la lista de PortAudio, igual que el VAD
 
        keywords = ((self.OUTPUT_DEVICE.lower(),) if self.OUTPUT_DEVICE
                    else ("respeaker", "xvf3800", "c16k6ch"))
 
        for attempt in range(1, retries + 1):
            devices = sd.query_devices()
            matches = []
            for i, dev in enumerate(devices):
                if any(k in dev["name"].lower() for k in keywords):
                    matches.append((i, dev["name"], dev["max_output_channels"]))
                    if dev["max_output_channels"] > 0:
                        return i
 
            self.get_logger().warning(
                f"[{attempt}/{retries}] Salida del ReSpeaker no disponible "
                f"({matches or 'no aparece'}). Reintentando...")
            time.sleep(wait_s)
            # refrescar la lista de dispositivos de PortAudio
            sd._terminate()
            sd._initialize()
 
        outputs = ", ".join(f"[{i}] {d['name']}" for i, d in enumerate(sd.query_devices())
                            if d["max_output_channels"] > 0)
        self.get_logger().error(f"Salidas de audio visibles: {outputs}")
 
        if self.ALLOW_SYSTEM_OUTPUT:
            default_out = sd.default.device[1]
            self.get_logger().error(
                "No se encontró el parlante del ReSpeaker: se usa la salida por defecto "
                "del sistema. La cancelación de eco NO va a funcionar.")
            return default_out
 
        raise RuntimeError(
            "No se encontró la salida del ReSpeaker. Sin su parlante no funciona la "
            "cancelación de eco. (Para usar otro parlante igual: allow_system_output:=true)")
 
    # ===== AUXILIARES =====
 
    def set_speaking(self, value: bool):
        with self.speaking_lock:
            if self.speaking == value:
                return
            self.speaking = value
        msg = Bool()
        msg.data = value
        self.RobotSpeaking.publish(msg)
        self.get_logger().info(f"RobotSpeaking = {value}")
 
    def is_valid(self, conversation_id: int) -> bool:
 
        # una frase sigue siendo valida si no hubo Stop y la conversacion no cambio
 
        return (not self.stop_event.is_set()) and conversation_id == self.current_conversation
 
    def flush_queues(self):
        dropped = 0
        for q in (self.text_queue, self.audio_queue):
            while True:
                try:
                    q.get_nowait()
                    dropped += 1
                except queue.Empty:
                    break
        if dropped:
            self.get_logger().info(f"Descartadas {dropped} frases pendientes")
 
    def prepare_audio(self, audio) -> np.ndarray:
        audio = np.squeeze(np.asarray(audio, dtype=np.float32))
        audio_16k = resample_poly(audio, 2, 3).astype(np.float32)  # 24k -> 16k
        return np.clip(audio_16k, -1.0, 1.0)
 
    # ===== CALLBACKS ROS (rapidos, nunca bloquean) =====
 
    def current_callback(self, msg):
        if msg.data != self.current_conversation:
            self.current_conversation = msg.data
            # lo que quedaba de la conversacion anterior ya no sirve
            self.flush_queues()
            # el Stop era para el turno anterior; la respuesta a la
            # interrupcion (turno nuevo) si debe sonar aunque "Go" llegue tarde
            self.stop_event.clear()
 
    def talk_callback(self, msg):
        if msg.data == "Stop":
            self.get_logger().info("Stop recibido: cortando audio y vaciando cola.")
            self.stop_event.set()
            self.flush_queues()
        elif msg.data == "Go":
            self.get_logger().info("Go recibido")
            self.stop_event.clear()
 
    def listener_callback(self, msg):
        text = msg.response.strip()
 
        if msg.conversation_id != self.current_conversation:
            self.get_logger().info(
                f"Descartando conversación {msg.conversation_id}; actual={self.current_conversation}")
            return
        if self.stop_event.is_set():
            self.get_logger().info("Descartando frase: Stop activo")
            return
        # filtra basura sin letras ni numeros (p. ej. el selector de variacion de los emojis)
        if not re.search(r"\w", text):
            self.get_logger().info(f"Ignorando texto sin contenido: {text!r}")
            return
 
        self.get_logger().info(f"Encolando para TTS: '{text}'")
        self.set_speaking(True)
        self.text_queue.put((msg.conversation_id, text))
 
    # ===== HILO 1: TEXTO -> AUDIO =====
 
    def generation_loop(self):
        while not self.shutdown_event.is_set():
            try:
                conv_id, text = self.text_queue.get(timeout=0.1)
            except queue.Empty:
                continue
 
            if not self.is_valid(conv_id):
                continue
 
            self.generating = True
            audio = None
            try:
                t0 = time.monotonic()
                with torch.inference_mode():
                    raw = self.voice.generate(text=text, instruct=self.voice_instruct)
                audio = self.prepare_audio(raw)
                self.get_logger().info(
                    f"Audio generado en {time.monotonic() - t0:.2f}s "
                    f"({len(audio) / self.out_rate:.1f}s de voz): '{text}'")
            except Exception as e:
                self.get_logger().error(f"Error generando audio: {e}")
 
            # encolar ANTES de bajar el flag, para que el hilo de reproduccion
            # nunca vea "nada pendiente" en medio
            if audio is not None and self.is_valid(conv_id):
                self.audio_queue.put((conv_id, text, audio))
            self.generating = False
 
    # ===== HILO 2: AUDIO -> PARLANTE =====
 
    def playback_loop(self):
        idle_since = None
        while not self.shutdown_event.is_set():
            try:
                conv_id, text, audio = self.audio_queue.get(timeout=0.05)
            except queue.Empty:
                busy = self.generating or not self.text_queue.empty()
                if busy or not self.speaking:
                    idle_since = None
                    continue
                if self.stop_event.is_set():
                    self.set_speaking(False)
                    idle_since = None
                    continue
                if idle_since is None:
                    idle_since = time.monotonic()
                elif time.monotonic() - idle_since > self.idle_grace:
                    self.set_speaking(False)
                    idle_since = None
                continue
 
            idle_since = None
            if self.is_valid(conv_id) and self.play(conv_id, audio):
                done = LLMResponse()
                done.conversation_id = conv_id
                done.response = text
                self.spoken_pub.publish(done)
 
    def play(self, conv_id, audio_16k) -> bool:
 
        # reproduce el audio; devuelve True solo si sono completo
        # se escribe lo mismo en ambos canales: el XVF3800 toma el canal
        # izquierdo como referencia para la cancelacion de eco
 
        bs = self.blocksize
        try:
            with sd.OutputStream(
                device=self.device_id,
                samplerate=self.out_rate,
                channels=self.out_channels,
                dtype="float32",
                blocksize=bs,
                latency="low",
            ) as stream:
                for start in range(0, len(audio_16k), bs):
                    if not self.is_valid(conv_id):
                        self.get_logger().info("Reproducción interrumpida.")
                        stream.abort()
                        return False
                    chunk = audio_16k[start:start + bs].reshape(-1, 1)
                    stream.write(np.tile(chunk, (1, self.out_channels)))
            return True
        except Exception as e:
            self.get_logger().error(f"Error reproduciendo TTS: {e}")
            return False
 
    # ===== CIERRE =====
 
    def destroy_node(self):
        self.shutdown_event.set()
        self.stop_event.set()
        self.gen_thread.join(timeout=2.0)
        self.play_thread.join(timeout=2.0)
        super().destroy_node()
 
 
def main(args=None):
    rclpy.init(args=args)
    omni_node = OmniVoice_Node()
    executor = SingleThreadedExecutor()
    executor.add_node(omni_node)
    try:
        # los callbacks no bloquean, asi que un executor de un hilo basta
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        omni_node.destroy_node()
        rclpy.try_shutdown()
 
 
if __name__ == '__main__':
    main()
 