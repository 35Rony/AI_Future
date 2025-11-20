from tflite_runtime.interpreter import Interpreter
from PIL import Image
import numpy as np
import time

def load_labels(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def set_input_tensor(interpreter, image):
    tensor_index = interpreter.get_input_details()[0]['index']
    input_tensor = interpreter.tensor(tensor_index)()[0]
    input_tensor[:, :] = image

def classify_image(interpreter, image, top_k=1):
    set_input_tensor(interpreter, image)
    interpreter.invoke()
    output_details = interpreter.get_output_details()[0]
    output = np.squeeze(interpreter.get_tensor(output_details['index']))
    scale, zero_point = output_details['quantization']
    output = scale * (output - zero_point)
    ordered = np.argpartition(-output, top_k)
    return [(i, output[i]) for i in ordered[:top_k]][0]

data_folder = "/home/pi/RecyclableClassifier/"
model_path = data_folder + "model.tflite"
label_path = data_folder + "labels.txt"

interpreter = Interpreter(model_path)
interpreter.allocate_tensors()

_, height, width, _ = interpreter.get_input_details()[0]['shape']

# Load and resize image
image = Image.open(data_folder + "sample.jpg").convert('RGB').resize((width, height))

start_time = time.time()
label_id, prob = classify_image(interpreter, image)
end_time = time.time()

labels = load_labels(label_path)
classification_label = labels[label_id]

print(f"Image Label: {classification_label}, Confidence: {prob*100:.2f}%")
print(f"Inference Time: {end_time - start_time:.3f} seconds")
