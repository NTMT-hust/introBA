import kagglehub

# Download latest version
path = kagglehub.dataset_download("rupakroy/online-payments-fraud-detection-dataset", output_dir="C:\\Nguyen Tri\\HUst\\introBA\\data")

print("Path to dataset files:", path)