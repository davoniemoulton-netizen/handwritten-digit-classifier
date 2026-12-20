import torch
from PIL import Image, ImageOps
from torchvision import transforms
from mnist_model import DigitCNN

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
    model.eval()

    img = Image.open("my_digit.png").convert("L")
    if img.getdata()[0] > 127:
        img = ImageOps.invert(img)
    img = ImageOps.autocontrast(img, cutoff=2)
    # img = img.point(lambda p: 255 if p > 100 else 0)
    img = img.resize((28, 28))
    img.save("debug.png")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    pred = int(torch.argmax(probs).item())
    print(f"Predicted digit: {pred} ({probs[pred].item() * 100:.1f}%)")
    for digit, p in enumerate(probs):
        print(f"  {digit}: {p.item() * 100:.1f}%")

if __name__ == "__main__":
    main()
