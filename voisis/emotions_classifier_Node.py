import json
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer
from voisis_interfaces.msg import LLMResponse
from std_msgs.msg import String

MODEL_ID = "SamLowe/roberta-base-go_emotions-onnx"
ALLOWED = ['neutral', 'joy', 'sadness', 'fear', 'confusion', 'caring', 'annoyance', 'anger', 'surprise', 'curiosity', 'excitement', 'disgust']


class emotion_classifier(Node):

    def __init__(self):
        super().__init__('emotion_class')

        self.BERT_subscription = self.create_subscription(
            LLMResponse, 'BERT_response', self.emotion_class, 10)
        
        self.emotion_publisher = self.create_publisher(
            String, 'emotion_score_json', 10)
        
        self.top_publisher = self.create_publisher(
            String,
            'emotion_top',
            10
        )

        model_path = hf_hub_download(MODEL_ID, "onnx/model_quantized.onnx")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.labels = AutoConfig.from_pretrained(MODEL_ID).id2label
        
        label_to_idx = {v: k for k, v in self.labels.items()}
        self.allowed_idx = [label_to_idx[l] for l in ALLOWED]
        
        self.declare_parameter('temperature', 1.0)
        self.declare_parameter('sample', True)

        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.get_logger().info('Modelo de emociones cargado')

    def emotion_class(self, msg):
        text = msg.response.strip()
        if not text:
            return

        enc = self.tokenizer(
            text, return_tensors="np", truncation=True, max_length=512)
        feed = {n: enc[n].astype(np.int64)
                for n in self.input_names if n in enc}

        logits = self.session.run(None, feed)[0][0]
        sub = logits[self.allowed_idx]

        # scores filtrados (sigmoide, como antes)
        probs = 1.0 / (1.0 + np.exp(-sub))
        scores = {ALLOWED[i]: round(float(p), 4) for i, p in enumerate(probs)}

        # elección con temperatura (softmax sobre el subconjunto)
        T = max(self.get_parameter('temperature').value, 1e-3)
        z = sub / T
        p = np.exp(z - z.max())
        p /= p.sum()

        if self.get_parameter('sample').value:
            i = int(np.random.choice(len(ALLOWED), p=p))
        else:
            i = int(np.argmax(p))

        out = String()
        out.data = json.dumps(scores)
        self.emotion_publisher.publish(out)

        top = String()
        top.data = json.dumps({"emotion": ALLOWED[i], "score": scores[ALLOWED[i]]})
        self.top_publisher.publish(top)


def main(args=None):
    rclpy.init(args=args)
    node = emotion_classifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()