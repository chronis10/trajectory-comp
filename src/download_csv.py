import os
try:
    import kaggle  
except ImportError:
    raise ImportError("Run: pip install kaggle  and set up ~/.kaggle/kaggle.json")
os.system(f'kaggle datasets download -d "{"thedevastator/detailed-labelled-fishing-trajectories-from-ais"}" --unzip')