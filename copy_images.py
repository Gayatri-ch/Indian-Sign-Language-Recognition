import os
import shutil

src = "c:/Users/gayat/OneDrive/Desktop/Projects/hgrs/dataset/own-data/own-data"
dst = "c:/Users/gayat/OneDrive/Desktop/Projects/hgrs/static/images"

os.makedirs(dst, exist_ok=True)
for i in range(ord('A'), ord('Z')+1):
    letter = chr(i)
    src_dir = os.path.join(src, letter)
    
    if os.path.exists(src_dir):
        files = os.listdir(src_dir)
        if len(files) > 0:
            shutil.copy(os.path.join(src_dir, files[0]), os.path.join(dst, f"{letter}.jpg"))
            print(f"Copied sample for {letter}")
    else:
        print(f"Directory {src_dir} not found.")
