"""Evaluate the original trained network on the held-out MNIST test set."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import sys
import json
import argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mnist_model import DigitCNN
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    model=DigitCNN()
    model.load_state_dict(torch.load(ROOT/'mnist_model.pth',map_location='cpu',weights_only=True))
    model.eval()
    test=datasets.MNIST(root=str(ROOT/'data'),train=False,download=True,transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))]))
    correct=total=0
    confusion=torch.zeros(10,10,dtype=torch.int64)
    with torch.inference_mode():
        for x,y in DataLoader(test,batch_size=128):
            p=model(x).argmax(1)
            correct+=int((p==y).sum());total+=len(y)
            confusion+=torch.bincount(y*10+p,minlength=100).reshape(10,10)
    result=json.dumps({'correct':correct,'total':total,'accuracy':correct/total,'confusion_matrix':confusion.tolist(),'method':'PyTorch inference on normalized held-out MNIST images'},indent=2)
    if args.output: args.output.write_text(result+'\n')
    print(result)
if __name__=='__main__':main()
