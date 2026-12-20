# Handwritten Digit Classifier

A Python machine learning project that uses a convolutional neural network (CNN) to classify handwritten digits from 0 to 9. The model is trained on MNIST and can predict digits from custom images, including photographs of handwritten numbers.

![Sample handwritten digit](my_digit.png)

## How it works

1. Train the CNN on grayscale, 28 × 28 pixel MNIST images.
2. Save the learned model weights.
3. Convert a custom image to grayscale, adjust its contrast, resize it, and normalize its pixel values.
4. Run inference and display the predicted digit and the model's softmax scores for all ten classes.

### Model architecture

| Layer | Configuration |
| --- | --- |
| Input | 1 × 28 × 28 |
| Convolution + ReLU + pooling | 32 channels; 14 × 14 |
| Convolution + ReLU + pooling | 64 channels; 7 × 7 |
| Dropout | 0.25 |
| Fully connected + ReLU | 128 units |
| Output | 10 class logits |

Training uses Adam (learning rate 0.001), cross-entropy loss, a batch size of 64, and three epochs.

## Example result

Using a photographed handwritten **5**, the project demo returned:

```text
Predicted digit: 5 (95.2%)
```

This is the model's confidence score for a single input, not its overall classification accuracy. A separate test-set evaluation is a planned improvement.

## Getting started

Install Python 3 and the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run a prediction with the included trained weights:

```bash
python predict.py
```

To try another image, replace `my_digit.png` with a picture of a single digit. The script also saves a preprocessed image as `debug.png`.

To train the model again:

```bash
python train.py
```

Training downloads MNIST automatically and overwrites `mnist_model.pth`. CUDA is used if available; otherwise, the model runs on CPU.

## Project files

- `mnist_model.py` — CNN architecture and forward pass
- `train.py` — training loop and model weight export
- `predict.py` — preprocessing and inference on a custom image
- `mnist_model.pth` — trained model weights
- `my_digit.png` — sample handwritten input
- `digit_1.png` and `digit_7.png` — additional digit images

## Engineering skills demonstrated

- Neural network design and supervised learning
- Data preprocessing and computer vision
- Python and PyTorch programming
- Model training and inference
- Debugging and interpreting classification results

## Future improvements

- Evaluate accuracy on the held-out MNIST test set.
- Improve cropping and centering for handwritten photographs.
- Add command-line image selection and a simple visual interface.
