"""
Web app: users type the 7 seed measurements and get the predicted wheat variety.
Run locally:  python app.py   (opens http://127.0.0.1:7860)
Deployed on Hugging Face Spaces (it runs this file automatically).
"""
import gradio as gr
import numpy as np
import tensorflow as tf

CLASSES = ["Kama", "Rosa", "Canadian"]
model = tf.keras.models.load_model("model/seeds_model.keras")


def predict(area, perimeter, compactness, kernel_length, kernel_width, asymmetry, groove_length):
    x = np.array([[area, perimeter, compactness, kernel_length,
                   kernel_width, asymmetry, groove_length]], dtype="float32")
    probs = model.predict(x, verbose=0)[0]
    return {CLASSES[i]: float(probs[i]) for i in range(3)}


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Area", value=15.26),
        gr.Number(label="Perimeter", value=14.84),
        gr.Number(label="Compactness", value=0.871),
        gr.Number(label="Kernel length", value=5.763),
        gr.Number(label="Kernel width", value=3.312),
        gr.Number(label="Asymmetry coefficient", value=2.221),
        gr.Number(label="Kernel groove length", value=5.22),
    ],
    outputs=gr.Label(label="Predicted variety"),
    title="Wheat Seed Classifier",
    description="Enter the measurements of a wheat kernel to predict its variety (Kama, Rosa or Canadian).",
    examples=[
        [15.26, 14.84, 0.871, 5.763, 3.312, 2.221, 5.22],   # Kama
        [17.63, 15.98, 0.8673, 6.191, 3.561, 4.076, 6.06],  # Rosa
        [11.84, 13.21, 0.8521, 5.175, 2.836, 3.598, 5.044], # Canadian
    ],
)

if __name__ == "__main__":
    demo.launch()
