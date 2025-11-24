import importlib

def ver(name):
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, '__version__', '?'))
    except Exception as e:
        print(name, 'import error:', e)

ver('torch')
ver('torchvision')
ver('torchaudio')

import torch
print("cuda_available:", torch.cuda.is_available())
print("torch.version.cuda:", torch.version.cuda)
