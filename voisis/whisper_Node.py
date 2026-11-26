# Recibe audio de smartVAD_Node.py y lo transcribe
# para luego publicarlo en BERT_prompt como mensaje inicial
import os
import re
import queue

import torch
from transformers import AutoModelForTDT, AutoProcessor
import rclpy
from rclpy.node import Node
import threading
from std_msgs.msg import Int32
from voisis_interfaces.msg import AudioRequest, TextRequest
import numpy as np
from scipy.io import wavfile

class ParakeetNode(Node):
    def __init__(self):
        super().__init__("parakeet_write_node")

        self.subscription = self.create_subscription(
            AudioRequest,
            "hearing_smart",
            self.transcription,
            10
        )
        
        self.current_sub = self.create_subscription(
            Int32,
            "CurrentConversation",
            self.current_callback,
            10
        )

        self.publisher_prompt = self.create_publisher(
            TextRequest,
            "BERT_prompt",
            10
        )

        self.TARGET_SAMPLE_RATE = 16000
        self.MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
        self.q = queue.Queue(maxsize=5)
        
        self.current_conversation = 0
        self.conv_lock = threading.Lock()
        
        self.HALLUCINATION_PATTERNS = [
            r"subt[ií]tulos",
            r"comunidad de amara",
            r"gracias por ver",
            r"suscr[ií]bete",
            r"¡Suscr[ií]bete!",
            r"nos vemos en el pr[oó]ximo",
            r"transcripci[oó]n realizada por",
            r"continuar[aá]",
            r"[\.]{3,}",
        ]
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        self.get_logger().info(f"Cargando {self.MODEL_ID} en {self.device}...")
        
        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForTDT.from_pretrained(
            self.MODEL_ID,
            dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        
        self.worker = threading.Thread(
            target=self.send_message,
            daemon=True
        )

        self.worker.start()
        self.get_logger().info("Parakeet TDT listo con el filtro de aluciinaciones")

    def current_callback(self, msg):
        with self.conv_lock:
            self.current_conversation = msg.data
            
    def hallucination(self,text):
        # Detecta alucinaciones
        clean_text = text.lower().strip()
        
        if len(clean_text) <= 1:
            return True
        
        for pattern in self.HALLUCINATION_PATTERNS:
            if re.search(pattern, clean_text):
                return True
            
        words = clean_text.split()
        if len(words) >= 3 and len(set(words)) == 1:
            return True
        
        return False
    
    def _load_audio_16k(self, audio_path: str):
            """Carga un WAV mono float32 normalizado a 16 kHz."""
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
            return rms > 0.005

    def _transcribe_audio(self, audio_float: np.ndarray) -> str:
        inputs = self.processor(
            audio_float,
            sampling_rate=self.TARGET_SAMPLE_RATE,
            return_tensors="pt",
        ).to(self.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.dtype)

        # Límite de pasos según la duración del audio (evita cortar frases largas
        # y el aviso de max_length=130). ~12.5 frames/s; margen amplio.
        seconds = len(audio_float) / self.TARGET_SAMPLE_RATE
        max_new_tokens = int(seconds * 30) + 64

        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        # TDT devuelve un objeto con .sequences y .durations: se decodifican solo los tokens
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        decoded = self.processor.batch_decode(sequences, skip_special_tokens=True)
        if not decoded:
            return ""
        return decoded[0].strip()
        
    def transcription(self, msg):
        conversation = msg.conversation_id
        audio = msg.audio_path
        
        with self.conv_lock:
            if conversation < self.current_conversation:
                self.get_logger().warning(
                    f"Descartando audio obsoleto ID={conversation} (Actual={self.current_conversation})"
                )
                self._cleanup_file(audio)
                return
        try:
            if self.q.full():
                _, old_audio = self.q.get_nowait()
                self._cleanup_file(old_audio)
            self.q.put_nowait((conversation, audio))
            
        except queue.Empty:
            pass
        
    def send_message(self):
        while rclpy.ok():
            try:
                conversation, audio = self.q.get(timeout=1)
                with self.conv_lock:
                    if conversation < self.current_conversation:
                        self.get_logger().info(
                            f"Cancelando transcripcion ID={conversation} por nueva interaccion ID={self.current_conversation}"
                        )
                        self._cleanup_file(audio)
                        continue
                if not os.path.exists(audio):
                    self.get_logger().warning(f"Archivo de audio no encontrado: {audio}")
                    continue
                try:
                    audio_float = self._load_audio_16k(audio)
                except Exception as e:
                    self.get_logger().error(f"Error leyendo audio {audio}: {e}")
                    self._cleanup_file(audio)
                    continue
                if not self.has_audio(audio_float):
                    self.get_logger().warning(f"Audio omitido por bajo RMS: {audio}")
                    self._cleanup_file(audio)
                    continue
                text_result = self._transcribe_audio(audio_float)
                if text_result and self.hallucination(text_result):
                    self.get_logger().warning(
                        f"Transcripcion filtrada como alucinacion [{conversation}]: '{text_result}'"
                    )
                    text_result = ""
                with self.conv_lock:
                    current_active = self.current_conversation
                if text_result and conversation >= current_active:
                    self.get_logger().info(f"Parakeet [{conversation}]: {text_result}")
                    msg_out = TextRequest()
                    msg_out.conversation_id = conversation
                    msg_out.text = text_result
                    self.publisher_prompt.publish(msg_out)
                else:
                    self.get_logger().warning(
                        f"Parakeet no produjo texto util para la conversacion {conversation}"
                    )
                self._cleanup_file(audio)
            except queue.Empty:
                continue
            except Exception as e:
                self.get_logger().error(f"Error en worker Parakeet: {repr(e)}")
                
    def _cleanup_file(self, path):
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception as e:
            self.get_logger().warning(f"No se pudo eliminar {path}: {e}")
            
def main(args=None):
    rclpy.init(args=args)
    node = ParakeetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
            
if __name__ == "__main__":
        main()