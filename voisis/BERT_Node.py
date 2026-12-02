# Usar el modelo INSTRUCT (con el base el robot "habla solo"):
# https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF  (Qwen2.5-3B-Instruct-Q4_K_M.gguf)
 
import os
import re
import time
import threading
 
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import String, Int32
 
from voisis_interfaces.msg import TextRequest, LLMResponse
from llama_cpp import Llama
 
 
# Emojis, pictogramas, banderas, dingbats, selectores de variación y ZWJ.
EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U000020E3"
    "]+"
)
 
# Modelos: se usa el primero que exista. El Instruct va primero;
# el base queda solo como respaldo (con error en el log).
# /models es el volumen de modelos del docker-compose (MODELS_HOST_DIR en el host)
MODEL_DIR = "/models"
MODEL_CANDIDATES = [
    "/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    "/home/voice_ws/src/voisis/llama/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    "/models/Qwen2.5-3B-Q4_K_M.gguf",
    "/home/voice_ws/src/voisis/llama/Qwen2.5-3B-Q4_K_M.gguf",
]
 
FALLBACK_TEXT = "Perdona, no te entendí bien. ¿Me lo repites?"
 
# Mensaje especial que envía smartVAD cuando el usuario lleva un rato sin responder
CHECK_PRESENCE_TOKEN = "[CHECK_PRESENCE]"
PRESENCE_FALLBACK_TEXT = "¿Sigues ahí?"
PRESENCE_NOTE = {
    "role": "system",
    "content": (
        "El usuario lleva un rato sin responder. Pregúntale de forma amable, "
        "en una sola frase corta, si sigue ahí. No digas nada más."
    ),
}
 
INTERRUPTION_NOTE = {
    "role": "system",
    "content": (
        "El usuario te interrumpió mientras hablabas. No repitas ni termines lo que "
        "estabas diciendo: responde directamente a lo que acaba de decir."
    ),
}
 
 
class BERT_node(Node):
 
    def __init__(self):
        super().__init__('BERT_llm_node')
 
        # ESTADO GENERACION
        self.current_conversation = 0
        self.generation_id = 0
        self.generation_lock = threading.Lock()
        self.llm_lock = threading.Lock()
 
        # HISTORIAL
        self.history = []                 # [{"role":..., "content":...}]
        self.max_history_msgs = 20        # 10 turnos user+assistant
        self.history_timeout = 120.0      # s sin hablar -> se borra el historial
        self.last_interaction = 0.0
 
        # CHEQUEOS DE PRESENCIA
        self.presence_checks = 0
        self.max_presence_checks = 2
 
        # LIMITE DE ORACIONES POR RESPUESTA
        # el modelo no siempre obedece al prompt, se corta en el codigo
        self.max_sentences = 2
 
        self.pending_turn = None          # {"conv": int, "sentences": [str]}
        self.spoken = {}                  # conv_id -> [frases reproducidas completas]
        self.spoken_lock = threading.Lock()
 
        # CALLBACK GROUPS
        # ahora puede entrar un prompt nuevo mientras otro está generando
        # cuando entra el nuevo, se cancela el anterior
        self.cb_group = ReentrantCallbackGroup()
 
        # ===== ROS =====
 
        self.llm_publisher = self.create_publisher(
            LLMResponse,
            'BERT_response',
            10)
 
        self.prompt_subscription = self.create_subscription(
            TextRequest,
            'BERT_prompt',
            self.prompt_callback,
            10,
            callback_group=self.cb_group)
 
        self.VAD_sub = self.create_subscription(
            String,
            'Stop_BP',
            self.talk_callback,
            10,
            callback_group=self.cb_group)
 
        self.current_subscription = self.create_subscription(
            Int32,
            'CurrentConversation',
            self.current_callback,
            10,
            callback_group=self.cb_group)
 
        self.spoken_subscription = self.create_subscription(
            LLMResponse,
            'TTS_spoken',
            self.spoken_callback,
            10,
            callback_group=self.cb_group)
 
        # ===== MODELO =====
 
        model_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
        if model_path is None:
            raise FileNotFoundError(
                "No se encontró ningún modelo GGUF. Buscados: " + ", ".join(MODEL_CANDIDATES))
        self.get_logger().info(f"Loading model: {model_path}")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=4096,
            n_threads=8,
            n_batch=512,
            n_ubatch=512,
            n_gpu_layers=-1,
            chat_format="chatml",
            verbose=False,
        )
        self.get_logger().info(f"Chat format: {self.llm.chat_format}")
        self.check_model(model_path)
 
        self.system_prompt = {
            "role": "system",
            "content": (
                "Eres Jaime, el robot mayordomo del Laboratorio de Robótica de la Universidad de Chile. "
                "Hablas con una persona cuyo nombre no conoces; ella NO se llama Jaime.\n"
                "Reglas de respuesta:\n"
                "1. Responde únicamente en español, de forma amable, natural y muy breve (máximo 2 oraciones).\n"
                "2. Responde solo a lo que te acaban de decir. Nunca escribas lo que diría el usuario "
                "ni repitas sus palabras.\n"
                "3. No inventes datos. Si te falta información, dilo con una frase corta.\n"
                "4. No uses emojis, símbolos, listas ni formato. Tu texto se convierte en voz.\n"
                "5. El texto del usuario viene de un reconocedor de voz y puede tener errores. "
                "Si no tiene sentido, pide amablemente que lo repita.\n"
                "6. Si una respuesta tuya anterior termina en '…', es porque te interrumpieron."
            ),
        }
        self.get_logger().info("Model loaded.")
 
    def check_model(self, model_path):
 
        # verifica que el GGUF cargado sea Instruct y no base
        # un modelo base "continua el texto": repite, escribe los turnos
        # del usuario y responde preguntas que nadie hizo
 
        md = self.llm.metadata
        model_name = md.get("general.name", "?")
        finetune = md.get("general.finetune", "?")
        has_template = "tokenizer.chat_template" in md
        self.get_logger().info(
            f"Modelo: name='{model_name}', finetune='{finetune}', chat_template={has_template}")
 
        if "instruct" not in f"{model_name} {finetune} {model_path}".lower() or not has_template:
            self.get_logger().error(
                "¡El modelo NO parece ser Instruct! Descarga Qwen2.5-3B-Instruct-Q4_K_M.gguf "
                f"en {MODEL_DIR}; con el modelo base el robot va a hablar solo.")
 
    # ===== CALLBACKS DE CONTROL =====
 
    def current_callback(self, msg):
        self.current_conversation = msg.data
        self.get_logger().info(f"Current conversation: {self.current_conversation}")
 
    def talk_callback(self, msg):
        if msg.data == "Stop":
            # El usuario empezó a hablar encima del robot: cortar lo que se
            # esté generando. NO bloqueamos prompts: el siguiente prompt ES
            # la interrupción y hay que contestarla.
            self.get_logger().info("Stop recibido. Cancelando generación actual.")
            self.cancel_current_generation()
        elif msg.data == "Go":
            self.get_logger().info("Go recibido.")
 
    def spoken_callback(self, msg):
        """Omni avisa cada frase que terminó de sonar completa."""
        with self.spoken_lock:
            self.spoken.setdefault(msg.conversation_id, []).append(msg.response)
 
    # ===== AUXILIARES GENERACION =====
 
    def cancel_current_generation(self) -> int:
        """Invalida la generación en curso y devuelve un id nuevo."""
        with self.generation_lock:
            self.generation_id += 1
            return self.generation_id
 
    def still_valid(self, generation_id, conversation_id):
        with self.generation_lock:
            same_gen = generation_id == self.generation_id
        return same_gen and conversation_id >= self.current_conversation
 
    def close_previous_turn(self) -> bool:
        """
        Pasa al historial lo que el robot DIJO de verdad en su turno anterior
        (no lo que el LLM generó). Devuelve True si ese turno fue interrumpido.
        """
        turn, self.pending_turn = self.pending_turn, None
        if turn is None:
            return False
 
        with self.spoken_lock:
            said = self.spoken.pop(turn["conv"], [])
            for k in [k for k in self.spoken if k < turn["conv"]]:
                del self.spoken[k]
 
        planned = turn["sentences"]
        if not planned:
            return False
 
        if len(said) >= len(planned):
            self.history.append({"role": "assistant", "content": " ".join(planned)})
            return False
 
        # Interrumpido: guardar solo lo que alcanzó a decir, marcado con '…'
        partial = " ".join(said).rstrip(".!? ")
        content = f"{partial}…" if partial else "…"
        self.history.append({"role": "assistant", "content": content})
        self.get_logger().info(
            f"Turno {turn['conv']} interrumpido: dijo {len(said)}/{len(planned)} frases")
        return True
 
    # ===== PROMPT CALLBACK =====
 
    def prompt_callback(self, msg):
        conversation_id = msg.conversation_id
 
        if conversation_id < self.current_conversation:
            self.get_logger().warning(
                f"Ignorando prompt antiguo ID={conversation_id} (actual={self.current_conversation})")
            return
 
        is_presence_check = msg.text.strip() == CHECK_PRESENCE_TOKEN
 
        # 1) Cancelar YA lo que se esté generando, antes de esperar el modelo.
        #    El bucle de la generación anterior ve el id distinto y suelta llm_lock.
        generation_id = self.cancel_current_generation()
        self.get_logger().info(f"Prompt recibido (conversation={conversation_id}): {msg.text}")
 
        # 2) Esperar a que el modelo quede libre.
        with self.llm_lock:
            # Mientras esperábamos pudo llegar un prompt aún más nuevo.
            if not self.still_valid(generation_id, conversation_id):
                self.get_logger().info(f"Prompt {conversation_id} superado por uno más nuevo")
                return
 
            if is_presence_check:
                self.handle_presence_check(generation_id, conversation_id)
                return
 
            # El usuario habló de verdad: se reinicia el contador de chequeos.
            self.presence_checks = 0
 
            # 3) Historial: cerrar el turno anterior con lo que realmente sonó.
            now = time.monotonic()
            if now - self.last_interaction > self.history_timeout:
                self.history = []
                self.pending_turn = None
                interrupted = False
            else:
                interrupted = self.close_previous_turn()
            self.last_interaction = now
 
            self.history.append({"role": "user", "content": msg.text})
 
            messages = [self.system_prompt] + self.history[-self.max_history_msgs:]
            if interrupted:
                # Nota solo para este prompt (no se guarda en el historial),
                # justo antes del mensaje del usuario.
                messages = messages[:-1] + [INTERRUPTION_NOTE] + messages[-1:]
 
            # 4) Generar y publicar frase a frase.
            sentences = []
            self.pending_turn = {"conv": conversation_id, "sentences": sentences}
            self.generate(
                messages, generation_id, conversation_id, sentences,
                user_text=msg.text,
            )
 
    def handle_presence_check(self, generation_id, conversation_id):
 
        # smartVAD avisa q usuario no responde
        # llm revisa si persona sigue presente
        # si no lo está, se borra el historial
 
        if self.presence_checks >= self.max_presence_checks:
            self.get_logger().info(
                f"Sin respuesta tras {self.presence_checks} chequeos de presencia: "
                "conversación terminada, se borra el historial.")
            self.history = []
            self.pending_turn = None
            return
 
        self.presence_checks += 1
        self.get_logger().info(
            f"Chequeo de presencia {self.presence_checks}/{self.max_presence_checks}")
 
        # Registrar lo último que dijo el robot. No se toca last_interaction:
        # el timeout del historial sigue contando desde lo último que dijo el usuario.
        self.close_previous_turn()
 
        messages = ([self.system_prompt]
                    + self.history[-self.max_history_msgs:]
                    + [PRESENCE_NOTE])
 
        sentences = []
        self.pending_turn = {"conv": conversation_id, "sentences": sentences}
        self.generate(
            messages, generation_id, conversation_id, sentences,
            max_tokens=30,
            fallback_text=PRESENCE_FALLBACK_TEXT,
            has_user_msg=False,
            max_sentences=1,
        )
 
    # ===== FILTRO DE ORACIONES =====
 
    @staticmethod
    def norm(text):
        return re.sub(r'[^\w\s]', '', text.lower()).strip()
 
    def accept_sentence(self, raw, user_text, sentences):
 
        # filtra lo que el modelo no deberia decir
        # devuelve (texto a publicar o None, cortar generacion: bool)
 
        text = self.clean_response(raw)
        if not re.search(r'\w', text):
            return None, False
        n = self.norm(text)
 
        # El modelo empezó a escribir el turno del usuario ("Oye Jaime, ...")
        if re.match(r'^(oye|hola|hey|disculpa|perdona)?\s*jaime\b', n):
            self.get_logger().warning(f"El LLM escribió un turno del usuario, se corta: {text!r}")
            return None, True
 
        # Eco de lo que dijo el usuario ("Yeah." -> "Yeah.")
        if user_text and n == self.norm(user_text):
            self.get_logger().warning(f"El LLM repitió al usuario, se omite: {text!r}")
            return None, False
 
        # Se repite a sí mismo ("Hold up. Hold up. Hold up...")
        if any(self.norm(s) == n for s in sentences):
            self.get_logger().warning(f"El LLM se repite, se corta: {text!r}")
            return None, True
 
        return text, False
 
    # ===== GENERACION =====
 
    def generate(self, messages, generation_id, conversation_id, sentences,
                 max_tokens=80, fallback_text=FALLBACK_TEXT, has_user_msg=True,
                 user_text=None, max_sentences=None):
        max_sentences = max_sentences or self.max_sentences
        sentence_buffer = ""
        finish_reason = None
        cut = False
        stream = None
        t0 = time.monotonic()
 
        try:
            stream = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3,
                repeat_penalty=1.15,
                stop=["<|im_start|>", "<|im_end|>", "<|endoftext|>",
                      "\nUsuario:", "\nUser:", "\nJaime:"],
                stream=True,
            )
 
            for chunk in stream:
                if not self.still_valid(generation_id, conversation_id):
                    # pending_turn conserva lo publicado hasta aquí; el próximo
                    # prompt lo cruzará con lo que Omni alcanzó a decir.
                    self.get_logger().info(f"Generación {generation_id} cancelada")
                    return
 
                choice = chunk["choices"][0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice["delta"].get("content", "")
                if not delta:
                    continue
                sentence_buffer += delta
 
                while True:
                    match = re.search(r'(.+?[.!?\n])', sentence_buffer, re.DOTALL)
                    if not match:
                        break
                    sentence_buffer = sentence_buffer[match.end():]
 
                    text, stop = self.accept_sentence(match.group(1), user_text, sentences)
                    if text:
                        sent = self.publish(text, conversation_id)
                        if sent:
                            sentences.append(sent)
                    if stop or len(sentences) >= max_sentences:
                        cut = True
                        break
                if cut:
                    break
 
            if not self.still_valid(generation_id, conversation_id):
                return
 
            # Último trozo sin puntuación: se dice solo si el modelo terminó solo.
            # Si se cortó por max_tokens ("length") es media frase: se descarta.
            if not cut and len(sentences) < max_sentences:
                if finish_reason == "length":
                    if sentence_buffer.strip():
                        self.get_logger().info(
                            f"Descartada frase cortada por max_tokens: {sentence_buffer.strip()!r}")
                else:
                    text, _ = self.accept_sentence(sentence_buffer, user_text, sentences)
                    if text:
                        sent = self.publish(text, conversation_id)
                        if sent:
                            sentences.append(sent)
 
            if not sentences:
                self.get_logger().warning("El LLM no produjo texto útil; enviando respuesta de respaldo.")
                sent = self.publish(fallback_text, conversation_id)
                if has_user_msg:
                    # "No te entendí" no es una respuesta real: no va al historial
                    self.pending_turn = None
                    if self.history and self.history[-1]["role"] == "user":
                        self.history.pop()
                elif sent:
                    # "¿Sigues ahí?" sí se guarda, para dar contexto a la respuesta
                    sentences.append(sent)
 
            self.get_logger().info(
                f"Generación {generation_id} terminada en {time.monotonic() - t0:.2f}s: "
                f"{' '.join(sentences)!r}")
 
        except Exception as e:
            self.get_logger().error(f"Inference failed: {type(e).__name__}: {e}")
            if self.still_valid(generation_id, conversation_id):
                self.publish(fallback_text, conversation_id)
 
        finally:
            if stream is not None:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
 
    # ===== LIMPIEZA Y PUBLICACION DE RESPUESTA =====
 
    def clean_response(self, text):
        text = EMOJI_RE.sub('', text)
        text = re.sub(r'<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>', '', text)
        text = re.sub(r'\[/?INST\]', '', text, flags=re.IGNORECASE)
        text = re.sub(r'###\s*(Response|User|Assistant|System)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'(?i)\b(user|assistant|system)\b\s*:?', '', text)
        text = re.sub(r'[*_#`]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
 
    def publish(self, text, conversation_id):
 
        # publica texto limpio
        # devuelve texto publicado o None
 
        text = self.clean_response(text)
        if not re.search(r'\w', text):
            return None
 
        msg_out = LLMResponse()
        msg_out.conversation_id = conversation_id
        msg_out.response = text
        self.llm_publisher.publish(msg_out)
        self.get_logger().info(f"Enviado a Omni (Conversation={conversation_id}): {text}")
        return text
 
 
def main(args=None):
    rclpy.init(args=args)
    node = BERT_node()
    executor = MultiThreadedExecutor(num_threads=4)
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
 