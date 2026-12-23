"""Export trained PyTorch state_dict to browser-friendly float32 binary."""
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
KEYS=['conv1.weight','conv1.bias','conv2.weight','conv2.bias','fc1.weight','fc1.bias','fc2.weight','fc2.bias']
def main():
    state=torch.load(ROOT/'mnist_model.pth',map_location='cpu',weights_only=True)
    with (ROOT/'docs'/'weights.bin').open('wb') as out:
        for name in KEYS:
            out.write(state[name].contiguous().numpy().astype('<f4').tobytes())
if __name__=='__main__': main()
