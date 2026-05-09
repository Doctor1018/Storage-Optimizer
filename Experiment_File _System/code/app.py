import os
import sys
from pathlib import Path

def scan_directory(path):
    for root, dirs, files in os.walk(path):
        for f in files:
            filepath = os.path.join(root, f)
            size = os.path.getsize(filepath)
            print(f'{filepath}: {size} bytes')

if __name__ == '__main__':
    scan_directory(sys.argv[1])
