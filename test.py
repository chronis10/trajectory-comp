"""
Comprehensive test suite for VQ-VAE trajectory compression experiment
Tests everything before running the actual experiments
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import json

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    RESET = '\033[0m'

def print_test(name, passed, message=""):
    status = f"{Colors.GREEN}✓ PASS{Colors.RESET}" if passed else f"{Colors.RED}✗ FAIL{Colors.RESET}"
    print(f"{status} {name}")
    if message and not passed:
        print(f"  {Colors.YELLOW}{message}{Colors.RESET}")
    return passed

def test_imports():
    """Test all required imports"""
    print("\n" + "="*60)
    print("TEST 1: Required Packages")
    print("="*60)
    
    all_passed = True
    
    try:
        import torch
        print_test("torch", True)
    except ImportError as e:
        all_passed = print_test("torch", False, str(e))
    
    try:
        import pandas
        print_test("pandas", True)
    except ImportError as e:
        all_passed = print_test("pandas", False, str(e))
    
    try:
        import sklearn
        print_test("scikit-learn", True)
    except ImportError as e:
        all_passed = print_test("scikit-learn", False, str(e))
    
    try:
        import matplotlib
        print_test("matplotlib", True)
    except ImportError as e:
        all_passed = print_test("matplotlib", False, str(e))
    
    try:
        import seaborn
        print_test("seaborn", True)
    except ImportError as e:
        all_passed = print_test("seaborn", False, str(e))
    
    try:
        import requests
        print_test("requests", True)
    except ImportError as e:
        all_passed = print_test("requests", False, str(e))
    
    return all_passed

def test_custom_modules():
    """Test custom module imports"""
    print("\n" + "="*60)
    print("TEST 2: Custom Modules")
    print("="*60)
    
    all_passed = True
    
    # Test traj_gen
    try:
        from traj_gen import TrajectoryDataset
        print_test("traj_gen.TrajectoryDataset", True)
    except ImportError as e:
        all_passed = print_test("traj_gen.TrajectoryDataset", False, 
                               "Need traj_gen.py with TrajectoryDataset class")
    
    # Test traj_vq
    try:
        from traj_vq import TrajectoryVQVAE
        print_test("traj_vq.TrajectoryVQVAE", True)
    except ImportError as e:
        all_passed = print_test("traj_vq.TrajectoryVQVAE", False,
                               "Need traj_vq.py with TrajectoryVQVAE class")
    
    # Test models
    try:
        from models import TinyCNNClassifier
        print_test("models.TinyCNNClassifier", True)
    except ImportError as e:
        all_passed = print_test("models.TinyCNNClassifier", False,
                               "Need models.py with TinyCNNClassifier class")
    
    # Test ais_dataset
    try:
        from ais_dataset import AISDataset
        print_test("ais_dataset.AISDataset", True)
    except ImportError as e:
        all_passed = print_test("ais_dataset.AISDataset", False,
                               "Need ais_dataset.py")
    
    return all_passed

def test_vqvae_model():
    """Test VQ-VAE model file exists and loads"""
    print("\n" + "="*60)
    print("TEST 3: VQ-VAE Model")
    print("="*60)
    
    all_passed = True
    
    # Check file exists
    exists = os.path.exists("trajectory_seq_vqvae.pth")
    all_passed = print_test("trajectory_seq_vqvae.pth exists", exists,
                            "Need trained VQ-VAE model file")
    
    if exists:
        try:
            from traj_vq import TrajectoryVQVAE
            vqvae = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024)
            state_dict = torch.load("trajectory_seq_vqvae.pth", map_location='cpu')
            vqvae.load_state_dict(state_dict)
            all_passed = print_test("VQ-VAE model loads", True)
        except Exception as e:
            all_passed = print_test("VQ-VAE model loads", False, str(e))
    
    return all_passed

def test_create_dummy_dataset():
    """Create a dummy AIS dataset for testing"""
    print("\n" + "="*60)
    print("TEST 4: Creating Dummy Dataset")
    print("="*60)
    
    # Create dummy data with all required columns
    num_vessels = 10
    points_per_vessel = 200
    
    data = []
    vessel_types = [30, 60, 70, 80]  # Fishing, Passenger, Cargo, Tanker
    
    for mmsi_idx in range(num_vessels):
        mmsi = 100000 + mmsi_idx
        vessel_type = vessel_types[mmsi_idx % len(vessel_types)]
        
        # Simple trajectory: random walk
        lon = -122.0
        lat = 37.0
        
        for point_idx in range(points_per_vessel):
            lon += np.random.randn() * 0.001
            lat += np.random.randn() * 0.001
            
            data.append({
                'MMSI': mmsi,
                'BaseDateTime': f'2024-01-01 00:{point_idx:02d}:00',
                'LAT': lat,
                'LON': lon,
                'VesselType': vessel_type
            })
    
    df = pd.DataFrame(data)
    df.to_csv('test_dummy.csv', index=False)
    
    passed = os.path.exists('test_dummy.csv')
    print_test("Dummy dataset created", passed)
    
    if passed:
        print(f"  Created {len(df)} rows, {num_vessels} vessels")
        print(f"  Vessel types: {df['VesselType'].unique()}")
    
    return passed

def test_ais_dataset_loading():
    """Test AISDataset can load dummy data"""
    print("\n" + "="*60)
    print("TEST 5: AIS Dataset Loading")
    print("="*60)
    
    all_passed = True
    
    try:
        from ais_dataset import AISDataset
        
        # Test with 3 classes
        ds3 = AISDataset('test_dummy.csv', window_size=64, num_classes=3)
        all_passed = print_test("Load 3-class dataset", True)
        print(f"  Windows: {len(ds3)}")
        
        # Test with 6 classes
        ds6 = AISDataset('test_dummy.csv', window_size=64, num_classes=6)
        all_passed = print_test("Load 6-class dataset", True)
        print(f"  Windows: {len(ds6)}")
        
        # Test with 9 classes
        ds9 = AISDataset('test_dummy.csv', window_size=64, num_classes=9)
        all_passed = print_test("Load 9-class dataset", True)
        print(f"  Windows: {len(ds9)}")
        
        # Test __getitem__
        traj, label = ds3[0]
        passed = (traj.shape == torch.Size([64, 2]) and isinstance(label, int))
        all_passed = print_test("Dataset __getitem__ returns correct format", passed,
                                f"Got shape {traj.shape}, label type {type(label)}")
        
    except Exception as e:
        all_passed = print_test("AISDataset loading", False, str(e))
    
    return all_passed

def test_vqvae_forward():
    """Test VQ-VAE forward pass with dummy data"""
    print("\n" + "="*60)
    print("TEST 6: VQ-VAE Forward Pass")
    print("="*60)
    
    all_passed = True
    
    try:
        from traj_vq import TrajectoryVQVAE
        from ais_dataset import AISDataset
        
        vqvae = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024)
        vqvae.load_state_dict(torch.load("trajectory_seq_vqvae.pth", map_location='cpu'))
        vqvae.eval()
        
        ds = AISDataset('test_dummy.csv', window_size=64, num_classes=3)
        traj, _ = ds[0]
        traj = traj.unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            z = vqvae.encoder(traj)
            passed = (z is not None and len(z.shape) >= 2)
            all_passed = print_test("VQ-VAE encoder", passed, f"Output shape: {z.shape if z is not None else 'None'}")
            
            import torch.nn.functional as F
            z_norm = F.normalize(z, dim=-1)
            z_q, _ = vqvae.quantizer(z_norm)
            # Expected shape: (batch, seq_len, embed_dim) = (1, 64, 128)
            passed = (z_q is not None and z_q.shape == torch.Size([1, 64, 128]))
            all_passed = print_test("VQ-VAE quantizer", passed, f"Output shape: {z_q.shape if z_q is not None else 'None'}")        
    except Exception as e:
        all_passed = print_test("VQ-VAE forward pass", False, str(e))
    
    return all_passed

def test_classifier():
    """Test classifier initialization and forward"""
    print("\n" + "="*60)
    print("TEST 7: Classifier")
    print("="*60)
    
    all_passed = True
    
    try:
        from models import TinyCNNClassifier
        
        for num_classes in [3, 6, 9]:
            clf = TinyCNNClassifier(input_dim=128, num_classes=num_classes)
            
            # Test forward pass
            dummy_input = torch.randn(4, 64, 128)  # (batch, seq_len, features)
            output = clf(dummy_input)            
            
            passed = (output.shape == torch.Size([4, num_classes]))
            all_passed = print_test(f"Classifier {num_classes}-class forward", passed,
                                   f"Expected [4, {num_classes}], got {output.shape}")
    
    except Exception as e:
        all_passed = print_test("Classifier", False, str(e))
    
    return all_passed

def test_traj_clas_script():
    """Test traj_clas.py can run on dummy data"""
    print("\n" + "="*60)
    print("TEST 8: traj_clas.py Execution")
    print("="*60)
    
    all_passed = True
    
    # Test with original (no compression)
    import subprocess
    
    cmd = [
        'python', 'traj_clas.py',
        '--dataset', 'test_dummy.csv',
        '--num-classes', '3',
        '--no-compression',
        '--output-name', 'test_run'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        passed = result.returncode == 0
        all_passed = print_test("traj_clas.py --no-compression", passed,
                                result.stderr if not passed else "")
        
        # Check outputs
        if passed:
            json_exists = os.path.exists('output/test_run_original_results.json')
            all_passed = print_test("  JSON output created", json_exists)
            
            cm_exists = os.path.exists('output/test_run_original_confusion.png')
            all_passed = print_test("  Confusion matrix created", cm_exists)
    
    except subprocess.TimeoutExpired:
        all_passed = print_test("traj_clas.py --no-compression", False, "Timeout after 60s")
    except Exception as e:
        all_passed = print_test("traj_clas.py --no-compression", False, str(e))
    
    # Test with compression
    cmd = [
        'python', 'traj_clas.py',
        '--dataset', 'test_dummy.csv',
        '--num-classes', '3',
        '--output-name', 'test_run'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        passed = result.returncode == 0
        all_passed = print_test("traj_clas.py with compression", passed,
                                result.stderr if not passed else "")
        
        if passed:
            json_exists = os.path.exists('output/test_run_compressed_results.json')
            all_passed = print_test("  JSON output created", json_exists)
            
            cm_exists = os.path.exists('output/test_run_compressed_confusion.png')
            all_passed = print_test("  Confusion matrix created", cm_exists)
    
    except subprocess.TimeoutExpired:
        all_passed = print_test("traj_clas.py with compression", False, "Timeout after 60s")
    except Exception as e:
        all_passed = print_test("traj_clas.py with compression", False, str(e))
    
    return all_passed

def test_json_format():
    """Test JSON output has correct format"""
    print("\n" + "="*60)
    print("TEST 9: JSON Output Format")
    print("="*60)
    
    all_passed = True
    
    json_file = 'output/test_run_original_results.json'
    
    if os.path.exists(json_file):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            required_keys = ['dataset', 'num_classes', 'compressed', 'f1_score', 'confusion_matrix']
            for key in required_keys:
                passed = key in data
                all_passed = print_test(f"  Has '{key}' field", passed)
            
            passed = isinstance(data['f1_score'], (int, float))
            all_passed = print_test("  f1_score is numeric", passed)
            
            passed = isinstance(data['confusion_matrix'], list)
            all_passed = print_test("  confusion_matrix is list", passed)
            
        except Exception as e:
            all_passed = print_test("JSON format", False, str(e))
    else:
        all_passed = print_test("JSON exists", False, f"{json_file} not found")
    
    return all_passed

def cleanup_test_files():
    """Clean up test files"""
    print("\n" + "="*60)
    print("Cleaning up test files...")
    print("="*60)
    
    files_to_remove = [
        'test_dummy.csv',
        'output/test_run_original_results.json',
        'output/test_run_compressed_results.json',
        'output/test_run_original_confusion.png',
        'output/test_run_compressed_confusion.png'
    ]
    
    for f in files_to_remove:
        if os.path.exists(f):
            os.remove(f)
            print(f"  Removed {f}")

def main():
    print("\n" + "="*60)
    print("VQ-VAE TRAJECTORY COMPRESSION - TEST SUITE")
    print("="*60)
    
    results = []
    
    # Run all tests
    results.append(("Imports", test_imports()))
    results.append(("Custom Modules", test_custom_modules()))
    results.append(("VQ-VAE Model", test_vqvae_model()))
    results.append(("Dummy Dataset Creation", test_create_dummy_dataset()))
    results.append(("AIS Dataset Loading", test_ais_dataset_loading()))
    results.append(("VQ-VAE Forward Pass", test_vqvae_forward()))
    results.append(("Classifier", test_classifier()))
    results.append(("traj_clas.py Execution", test_traj_clas_script()))
    results.append(("JSON Output Format", test_json_format()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    for name, result in results:
        status = f"{Colors.GREEN}✓{Colors.RESET}" if result else f"{Colors.RED}✗{Colors.RESET}"
        print(f"{status} {name}")
    
    print("\n" + "="*60)
    if passed == total:
        print(f"{Colors.GREEN}ALL TESTS PASSED ({passed}/{total}){Colors.RESET}")
        print("="*60)
        print("\nYou can now run:")
        print("  python download_all_datasets.py")
        print("  python run_experiment.py")
        cleanup_test_files()
        return 0
    else:
        print(f"{Colors.RED}SOME TESTS FAILED ({passed}/{total}){Colors.RESET}")
        print("="*60)
        print("\nFix the issues above before running experiments.")
        print("Keep test files for debugging? (y/n): ", end='')
        choice = input().lower()
        if choice != 'y':
            cleanup_test_files()
        return 1

if __name__ == "__main__":
    sys.exit(main())