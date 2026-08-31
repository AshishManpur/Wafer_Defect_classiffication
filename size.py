import os

def get_folder_size_mb(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)

size_mb = get_folder_size_mb("edge_defect_cnn_tf")
print(f"✅ Model size: {size_mb:.2f} MB")