# Trajectory Analysis with VQ-VAE

This project uses a Vector Quantized-Variational Autoencoder (VQ-VAE) to learn representations of trajectory data. These representations can then be used for tasks like classification.


## Setup

### 1. Create a Virtual Environment

It is recommended to use a virtual environment to manage project dependencies.

```bash
python -m venv vq-env
```

### 2. Activate the Virtual Environment

**On macOS and Linux:**

```bash
source vq-env/bin/activate
```

**On Windows:**

```bash
.\vq-env\Scripts\activate
```

### 3. Install Dependencies

Install the required Python libraries using pip:

```bash
pip install -r requirements.txt
```

## Scripts

### `traj_gen.py`

This script generates a dataset of 2D trajectories. It can create both normal (e.g., 'ship', 'spiral') and abnormal (e.g., 'looping', 'erratic_jump') patterns.

### `train_traj.py`

This script trains the VQ-VAE model on the generated trajectory data. The trained model is saved to `trajectory_seq_vqvae.pth`.

### `traj_vq.py`

This script defines the VQ-VAE model, including the encoder, decoder, and vector quantizer components.

### `models.py`

This script contains additional models, such as the `TinyCNNClassifier` used for classifying trajectories.

### `traj_clas.py`

This script trains a classifier on the learned representations from the VQ-VAE. It loads the pretrained VQ-VAE, generates trajectory data, and then trains a simple CNN to classify the trajectories as normal or abnormal. The results, including a confusion matrix, are saved to the `output` directory.

## Usage

### Train VQ-VAE
To train the VQ-VAE model, run the following command:

```bash
python train_traj.py
```

![vq-vae1](assets/recon_0100.png)
![vq-vae2](assets/recon_310400.png)
![vq-vae3](assets/recon_311600.png)

### Train Classifier
To train the classifier, run the following command:

```bash
python traj_clas.py
```
This will load the pretrained VQ-VAE model, generate trajectory data, and train a CNN classifier. The results will be saved in the `output` directory.

![confusion_matrix](assets/confusion_matrix.png)

### Customizing Trajectory Generation

You can customize the generated trajectories by modifying the parameters of the `TrajectoryDataset` class in `traj_gen.py` or in the training scripts (`train_traj.py`, `traj_clas.py`).

The key parameters are:

- `num_trajectories`: The total number of trajectories to generate.
- `trajectory_length`: The number of points in each trajectory.
- `window_sizes`: A list of window sizes to extract from each trajectory.
- `abnormal_prob`: The probability of generating an abnormal trajectory.

For example, to generate a smaller dataset with a higher probability of abnormal trajectories, you could modify the `TrajectoryDataset` instantiation in `train_traj.py` like this:

```python
dataset = TrajectoryDataset(
    num_trajectories=10_000,  # Generate 10,000 trajectories
    trajectory_length=256,    # Each with 256 points
    window_sizes=[32, 64],    # Extract windows of 32 and 64 points
    abnormal_prob=0.5         # 50% chance of being abnormal
)
```

### Customizing the VQ-VAE Model

You can change the architecture of the VQ-VAE model by modifying the parameters of the `TrajectoryVQVAE` class in `train_traj.py`.

The key parameters are:

- `embedding_dim`: The dimensionality of the latent space embeddings.
- `num_embeddings`: The number of discrete latent vectors in the codebook.
- `commitment_cost`: A hyperparameter that balances the reconstruction loss and the commitment loss.

For example, to use a larger codebook and a different embedding dimension, you could modify the model instantiation in `train_traj.py` as follows:

```python
model = TrajectoryVQVAE(
    embedding_dim=256,       # Higher-dimensional latent space
    num_embeddings=2048,     # More vectors in the codebook
    commitment_cost=0.5      # Adjust commitment cost if needed
).to(device)
```

