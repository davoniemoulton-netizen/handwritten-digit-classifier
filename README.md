# Handwritten Digit Classifier

An interactive machine learning project based on a Python/PyTorch convolutional neural network (CNN) trained on MNIST. The web demo uses the same original trained model weights, with inference performed locally in the browser.

## Try the application

Open `demo.html` locally by double-clicking it. Draw a single digit, choose **Predict**, and view the predicted digit, confidence, all ten class probabilities, and the 28 × 28 input preview. You can also upload an image or try the built-in sample.

The hosted version is in `docs/`. To serve it locally:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/docs/. To publish the static app, configure GitHub Pages to deploy from the `main` branch and `/docs` folder. No server-side inference is required.

## Results

| Metric | Result |
| --- | ---: |
| Held-out MNIST test accuracy | 98.56% |
| Correct predictions | 9,856 |
| Test examples | 10,000 |
| Trainable parameters | 421,642 |

The held-out test evaluation used the original float32 weights and the same normalization as training. Dropout was disabled during inference. This is test-set accuracy on standard MNIST images, not a guarantee of performance on photos or drawings. A separate photographed-digit demo previously returned a 95.2% confidence score for a single handwritten 5.

The full confusion matrix is included in [metrics.json](docs/metrics.json).

## Model architecture

| Layer | Configuration |
| --- | --- |
| Input | 1 × 28 × 28 |
| Convolution + ReLU + max pooling | 32 channels; 14 × 14 |
| Convolution + ReLU + max pooling | 64 channels; 7 × 7 |
| Dropout | 0.25 (training only) |
| Fully connected + ReLU | 128 units |
| Output | 10 class logits |

Original training: Adam, learning rate 0.001, cross-entropy loss, batch size 64, three epochs. The browser implementation performs the same convolution, pooling, dense layers and softmax without needing PyTorch at runtime.

## Python workflow

```bash
python3 -m pip install -r requirements.txt
python3 predict.py
python3 tools/evaluate.py
```

The evaluation script downloads the held-out MNIST test set if needed. To retrain the model and refresh browser weights:

```bash
python3 train.py
python3 tools/export_browser.py
python3 tools/evaluate.py --output docs/metrics.json
python3 tools/build_demo.py
```

## Project files

- `mnist_model.py`, `train.py`, `predict.py`: original PyTorch architecture, training and command-line prediction
- `mnist_model.pth`: original trained weights
- `docs/`: web interface, browser inference, weights and evaluation results
- `demo.html`: portable standalone offline version
- `tools/`: evaluation, weight export and offline demo build scripts
- `my_digit.png`, `examples/`: example digit images

## Validation and limitations

The original checkpoint was evaluated with a NumPy forward pass on all 10,000 held-out MNIST test images. The JavaScript implementation was compared against that reference on 12 MNIST inputs, with maximum softmax probability difference below 0.000001. Python/PyTorch evaluation is provided for independent reproduction. The browser UI still requires manual end-to-end testing. Uploaded photos vary in cropping, illumination and background and may produce unreliable predictions.

