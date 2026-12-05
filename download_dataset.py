import kagglehub

path = kagglehub.dataset_download("janstaffa/euro-coins-dataset", output_dir='dataset')

print("Path to dataset files:", path)