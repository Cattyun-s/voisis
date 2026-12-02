# Recibe audio de smartVAD_Node, lo transcribe con Parakeet TDT
# y lo publica en BERT_prompt.
# Tambien publica CurrentConversation, SOLO cuando la transcripcion es
# valida: asi un ruido o el eco del robot no cancelan la respuesta en curso.
 
import os
import re
import time
import queue
import threading
 
import numpy as np
import torch
from scipy.io import wavfile
from transformers import AutoModelForTDT, AutoProcessor
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from std_msgs.msg import Int32
from voisis_interfaces.msg import AudioRequest, TextRequest
 
 
class ParakeetNode(Node):
 
    def __init__(self):
        super().__init__("parakeet_write_node")
 
        self.TARGET_SAMPLE_RATE = 16000
        self.MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
        self.MIN_RMS = 0.005
 
        # ESTADO COMPARTIDO ENTRE HILOS
        self.current_conversation = 0
        self.conv_lock = threading.Lock()
        self.audio_queue = queue.Queue(maxsize=5)   # (conversation_id, audio_path)
        self.shutdown_event = threading.Event()
 
        # FILTRO DE ALUCINACIONES
        self.HALLUCINATION_PATTERNS = [
            r"subt[ií]tulos",
            r"comunidad de amara",
            r"gracias por ver",
            r"suscr[ií]bete",
            r"nos vemos en el pr[oó]ximo",
            r"transcripci[oó]n realizada por",
            r"continuar[aá]",
            r"[\.]{3,}",
        ]
 
        # ===== MODELO =====
 
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
 
        self.get_logger().info(f"Cargando {self.MODEL_ID} en {self.device}...")
        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForTDT.from_pretrained(
            self.MODEL_ID,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
 
        # ===== ROS =====
 
        self.publisher_prompt = self.create_publisher(
            TextRequest,
            "BERT_prompt",
            10)
 
        self.current_publisher = self.create_publisher(
            Int32,
            "CurrentConversation",
            10)
 
        self.audio_subscription = self.create_subscription(
            AudioRequest,
            "hearing_smart",
            self.audio_callback,
            10)
 
        # tambien llega lo que publica este mismo nodo y el chequeo de presencia del VAD
        self.current_subscription = self.create_subscription(
            Int32,
            "CurrentConversation",
            self.current_callback,
            10)
 
        # HILO DE TRABAJO
        self.worker = threading.Thread(target=self.transcription_loop, daemon=True)
        self.worker.start()
 
        self.get_logger().info("Parakeet TDT listo con el filtro de alucinaciones")
 
    # ===== AUXILIARES =====
 
    def is_current(self, conversation_id: int) -> bool:
        with self.conv_lock:
            return conversation_id >= self.current_conversation
 
    def flush_older_than(self, conversation_id: int):
 
        # saca de la cola los audios de conversaciones anteriores
 
        kept, dropped = [], 0
        while True:
            try:
                item = self.audio_queue.get_nowait()
            except queue.Empty:
                break
            if item[0] < conversation_id:
                self._cleanup_file(item[1])
                dropped += 1
            else:
                kept.append(item)
        for item in kept:
            self.audio_queue.put_nowait(item)
        if dropped:
            self.get_logger().info(f"Descartados {dropped} audios de conversaciones anteriores")
 
    def _cleanup_file(self, path):
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception as e:
            self.get_logger().warning(f"No se pudo eliminar {path}: {e}")
 
    # ===== CALLBACKS ROS (rapidos, nunca bloquean) =====
 
    def current_callback(self, msg):
        with self.conv_lock:
            changed = msg.data > self.current_conversation
            if changed:
                self.current_conversation = msg.data
        if changed:
            self.flush_older_than(msg.data)
 
    def audio_callback(self, msg):
        conversation_id = msg.conversation_id
        audio_path = msg.audio_path
 
        if not self.is_current(conversation_id):
            self.get_logger().warning(
                f"Descartando audio obsoleto ID={conversation_id} "
                f"(actual={self.current_conversation})")
            self._cleanup_file(audio_path)
            return
 
        # si la cola esta llena, se descarta el audio mas antiguo
        if self.audio_queue.full():
            try:
                _, old_path = self.audio_queue.get_nowait()
                self._cleanup_file(old_path)
                self.get_logger().warning("Cola de audio llena: descartado el más antiguo")
            except queue.Empty:
                pass
        try:
            self.audio_queue.put_nowait((conversation_id, audio_path))
        except queue.Full:
            self._cleanup_file(audio_path)
 
    # ===== AUDIO =====
 
    def _load_audio_16k(self, audio_path: str):
 
        # carga un WAV como mono float32 normalizado a 16 kHz
 
        rate, audio = wavfile.read(audio_path)
        if audio.size == 0:
            return None
 
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
 
        if np.issubdtype(audio.dtype, np.integer):
            max_val = float(np.iinfo(audio.dtype).max)
            audio_float = audio.astype(np.float32) / max_val
        else:
            audio_float = audio.astype(np.float32)
 
        if rate != self.TARGET_SAMPLE_RATE and len(audio_float) > 1:
            duration = len(audio_float) / float(rate)
            target_len = max(1, int(round(duration * self.TARGET_SAMPLE_RATE)))
            old_idx = np.linspace(0.0, len(audio_float) - 1, num=len(audio_float))
            new_idx = np.linspace(0.0, len(audio_float) - 1, num=target_len)
            audio_float = np.interp(new_idx, old_idx, audio_float).astype(np.float32)
 
        return audio_float
 
    def has_audio(self, audio_float) -> bool:
        if audio_float is None or len(audio_float) == 0:
            return False
        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        self.get_logger().info(f"Audio RMS: {rms:.6f}")
        return rms > self.MIN_RMS
 
    def hallucination(self, text: str) -> bool:
        clean_text = text.lower().strip()
 
        # sin letras ni numeros (p. ej. solo puntuacion)
        if not re.search(r"\w", clean_text) or len(clean_text) <= 1:
            return True
 
        for pattern in self.HALLUCINATION_PATTERNS:
            if re.search(pattern, clean_text):
                return True
 
        words = clean_text.split()
        if len(words) >= 3 and len(set(words)) == 1:
            return True
 
        return False
 
    def _transcribe_audio(self, audio_float: np.ndarray) -> str:
        inputs = self.processor(
            audio_float,
            sampling_rate=self.TARGET_SAMPLE_RATE,
            return_tensors="pt",
        ).to(self.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.dtype)
 
        # limite de pasos segun la duracion (~12.5 frames/s; margen amplio)
        seconds = len(audio_float) / self.TARGET_SAMPLE_RATE
        max_new_tokens = int(seconds * 30) + 64
 
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
 
        # TDT devuelve un objeto con .sequences y .durations
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        decoded = self.processor.batch_decode(sequences, skip_special_tokens=True)
        return decoded[0].strip() if decoded else ""
 
    # ===== HILO DE TRABAJO: audio -> texto -> BERT_prompt =====
 
    def transcription_loop(self):
        while not self.shutdown_event.is_set():
            try:
                conversation_id, audio_path = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
 
            try:
                self.process(conversation_id, audio_path)
            except Exception as e:
                self.get_logger().error(f"Error en worker Parakeet: {type(e).__name__}: {e}")
            finally:
                self._cleanup_file(audio_path)
 
    def process(self, conversation_id, audio_path):
        if not self.is_current(conversation_id):
            self.get_logger().info(
                f"Cancelando transcripción ID={conversation_id} "
                f"por nueva interacción ID={self.current_conversation}")
            return
 
        if not os.path.exists(audio_path):
            self.get_logger().warning(f"Archivo de audio no encontrado: {audio_path}")
            return
 
        audio_float = self._load_audio_16k(audio_path)
        if not self.has_audio(audio_float):
            self.get_logger().warning(f"Audio omitido por bajo RMS: {audio_path}")
            return
 
        t0 = time.monotonic()
        text = self._transcribe_audio(audio_float)
        elapsed = time.monotonic() - t0
 
        if not text:
            self.get_logger().warning(f"Parakeet no produjo texto [{conversation_id}]")
            return
        if self.hallucination(text):
            self.get_logger().warning(
                f"Transcripción filtrada como alucinación [{conversation_id}]: '{text}'")
            return
 
        # pudo llegar una conversacion nueva mientras transcribiamos
        if not self.is_current(conversation_id):
            self.get_logger().info(
                f"Transcripción ID={conversation_id} obsoleta al terminar; no se publica")
            return
 
        # transcripcion valida: AHORA si empieza la conversacion nueva
        # (Omni corta lo que estaba diciendo y el LLM cancela lo anterior)
        with self.conv_lock:
            self.current_conversation = max(self.current_conversation, conversation_id)
        current_msg = Int32()
        current_msg.data = conversation_id
        self.current_publisher.publish(current_msg)
 
        msg_out = TextRequest()
        msg_out.conversation_id = conversation_id
        msg_out.text = text
        self.publisher_prompt.publish(msg_out)
        self.get_logger().info(f"Parakeet [{conversation_id}] ({elapsed:.2f}s): {text}")
 
    # ===== CIERRE =====
 
    def destroy_node(self):
        self.shutdown_event.set()
        self.worker.join(timeout=2.0)
        # borrar los WAV que quedaron en cola
        while True:
            try:
                _, path = self.audio_queue.get_nowait()
                self._cleanup_file(path)
            except queue.Empty:
                break
        super().destroy_node()
 
 
def main(args=None):
    rclpy.init(args=args)
    node = ParakeetNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        # los callbacks no bloquean, asi que un executor de un hilo basta
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
 
 
if __name__ == "__main__":
    main()
 