'''
Architecture-agnostic functions for ML. 
Contains functions for things like training, loading datasets, shuffling data, saving, inference, plotting. 
'''
import os
import re
import json
import pickle
import tempfile
import datetime
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import random_split, DataLoader
from ray import tune


def shuffle_and_split(data: dict, dataset_class, featurize, val_split: float, test_split: float, seed: int):
    '''
    Given a dataset, randomly shuffle based on the split fraction and save out train, validation, and test sets.
    Datasets are saved as torch tensors.
    This is only done once per model training.

    Parameters
    ---
    data: dict
        Dictionary of sequence-label pairs.
        Will be converted to a Torch Dataset object.
    dataset_class: class
        A Dataset class (not an instance) that takes (data, featurize), e.g. CNNDataset
    featurize: callable
        Type of featurization object from sequence_featurizer. Called on each sequence. 
    val_split: float
        Fraction that should be reserved for validation data.
    test_split: float
        Fraction that should be reserved for test data.
    seed: int
        Fixed seed for generating train/test splits

    Returns
    ---
    train_ds: torch tensor
    val_ds: torch tensor
    test_ds: torch tensor
        Saves train/val/test splits from input data. Sequence information is featurized here.
    '''
    #create Torch Dataset object using incoming data
    torch_data = dataset_class(data, featurize)

    #split into train, validation, and test sets 
    generator = torch.Generator().manual_seed(seed) #TODO: change to random eventually
    train_ds, val_ds, test_ds = random_split(torch_data, [1 - val_split - test_split, val_split, test_split], generator=generator)

    #train_data = DataLoader(train_ds, batch_size, shuffle=True)
    #val_data = DataLoader(val_ds, batch_size, shuffle=True)
    #test_data = DataLoader(test_ds, batch_size, shuffle=True)

    #I also probably need to get the embedding dimension here 
    #return as (batch, seq_len, features)
    return train_ds, val_ds, test_ds


class EarlyStopper:
    '''
    Implement early stopping during training.
    Stops training when validation loss has not improved by at least min_delta for patience epochs in a row.
    '''
    def __init__(self, patience=1, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss - self.min_delta:
            self.min_validation_loss = validation_loss
            self.counter=0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
        return self.counter >= self.patience 

def train_one_epoch(dataloader, model, optimizer, loss_fn, DEVICE):
    '''
    Runs one single training epoch. 

    Parameters
    ---
    dataloader: DataLoader
        Tensor DataLoader object containing training data. 
    model: nn.Module 
        Any model that maps (batch, seq_len, feature_dim) to (batch,)
        Example: ConfigurableCNN object 
    optimizer: torch Optimizer object 
        E.g. Adam optimizer 
    loss_fn: torch.nn loss object
        e.g. nn.MSELoss()
    DEVICE: torch device object
        e.g. CUDA if available 

    Returns
    ---
    loss / n : float
        Average loss over the batch where n is batch size 
    '''

    model.train()
    total_loss, n = 0.0, 0
    for x, y in dataloader:
        x, y = x.to(DEVICE), y.to(DEVICE) # x = (batch, seq_len, feature_dim) 
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad() #clear previous gradients 
        loss.backward() # evaluate how weights contributed to loss
        optimizer.step() #update weights to reduce error 
        total_loss += loss.item() * len(x)  # len(x) is batch size, normalize by batch size 
        n += len(x) # increase total batch size sum 

    return total_loss / n # average loss per sample in a single epoch

@torch.no_grad() #disable gradient/weight updating 
def eval_model(dataloader, model, loss_fn, DEVICE):
    '''
    Evaluation method. No weights are updated here. 
    Similar to train, except that the gradient is not reset to zero and weights are not computed. 
    '''
    model.eval()
    loss, n = 0.0, 0 
    for x, y in dataloader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss += loss_fn(pred, y).item() * len(x) # return total loss since loss_fn returns mean 
        n += len(x)

    return loss / n 



def train(train_ds, val_ds, batch_size, model, loss_fn, lr, epochs, save_path: str, optimizer='Adam', patience=None, min_delta=0.0, DEVICE=None): #TODO: min_delta...should be adjusted per feature? Depending on label? 
    '''
    Load model and train.
    Calculate loss and readjust weights based on loss. 
    Uses the train_one_epoch and eval_model methods above. 
    Impelements early stopping.

    Parameters
    ---
    train_ds: Dataset
        Training split as Dataset object
    val_ds: Dataset
        Validation split as Dataset object 
    batch_size: int
        Batch size of sequences for a given training round  
    model: model class object
        E.g. ConfigurableCNN model 
    loss_fn: loss object
        E.g. torch.MSELoss
    lr: float
        Learning rate 
    epochs: int
        Max number of epochs 
    save_path: str
        Location to save the best model 
    DEVICE: str
        Cuda or cpu 

    Returns
    ---
    history: model.pt 
        Loadable pytorch model weights. These are weights from the lowest loss in training. 
    '''

    DEVICE = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size) #no shuffle for validation

    #initialize weights for LazyLinear before creating optimizer 
    #model.eval()
    #with torch.no_grad():
        #initial_weights, _ = next(iter(val_loader))
        #model(initial_weights.to(device))
    
    opt = getattr(torch.optim, optimizer) #returns optimizer
    optim_obj = opt(model.parameters(), lr=lr)

    #optimizer = torch.optim.Adam(model.parameters(), lr=lr) #hard code adam optimizer 

    history = [] #keep track of training history 
    best_val = float("inf") #infinity to start with loss 
    early_stopper = EarlyStopper(patience, min_delta) if patience is not None else None 
    for epoch in range(epochs):
        train_loss = train_one_epoch(train_loader, model, optim_obj, loss_fn, DEVICE)
        val_loss = eval_model(val_loader, model, loss_fn, DEVICE)
        history.append((train_loss, val_loss))
    
        print(f'Epoch: {epoch + 1}')
        print(f'Training loss: {train_loss:.4f}, val loss: {val_loss:.4f}')

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path) #only save if the model improves 

        if early_stopper is not None and early_stopper.early_stop(val_loss):
                break
    return history 

#----Ray Tune Implementation----#
def train_tune(config, train_ds, val_ds, in_channels, seq_len, loss_fn, build_model):
    '''
    Hyperparameter optimization using Ray Tune.
    This method passes in the hyperparameters to be tuned from the config dict. 

    Parameters
    ---
    config: dict
        Variables to configure within the model
    train_ds: Dataset
        Training data represented as a Dataset object post-featurization
    val_ds: Dataset
        Validation data represented as a Dataset object 
    in_channels: int
        Number of features used to represent the input (calculated automatically during featurization as feature_dim)
    seq_len: int
        Size of the input sequence 
    loss_fn: nn.loss_function
        Loss function
    build_model: callable 
        build_model(config, in_channels, seq_len) -> nn.Module.

    

    Returns
    ---
    Checkpoint files for the best model found. 
    '''
    device = "cuda" if torch.cuda.is_available() else "cpu" #maybe pass in explicit DEVICE variable? 

    train_loader = DataLoader(train_ds, config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, config['batch_size']) #no shuffling for validation 

    #instantiate model
    

    model = build_model(config, in_channels, seq_len).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    loss_fn = loss_fn

    #load a checkpoint if it exists, start from the recorded epoch
    start_epoch = 0
    checkpoint = tune.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as d:
            state = torch.load(os.path.join(d, 'state.pt'), map_location=device)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer']) 
        start_epoch = state['epoch'] + 1
    
    #run training and validation
    for epoch in range(start_epoch, config['epochs']):
        train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, device)
        val_loss = eval_model(val_loader, model, loss_fn, device)

        # save a temporary file 
        with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
            torch.save(
                {'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch}, 
                os.path.join(temp_checkpoint_dir, 'state.pt'),
            )
            tune.report(
                {'train_loss': train_loss, 'val_loss': val_loss},
                checkpoint = tune.Checkpoint.from_directory(temp_checkpoint_dir)
            )

def trainable(train_ds, val_ds, loss_fn, in_channels, seq_len, build_model, cpus=1, gpus_per_trial=0):
    '''
    Executes a single hyperparameter configuration using Ray Tune. 
    Passes all of the parameters that are constant between trials.
    Wrapping the trainable with_parameters allows passing of training data and other parameters that are constant between trials. 

    Parameters
    ---
    config: dict
        Dictionary with parameters for Ray Tune to test. Batch size is used here.
    train_ds: Dataset 
        Train split as Dataset object. This is turned into a DataLoader in the training function. 
    val_ds: Dataset
        Validation split as Dataset object. This is turned into a DataLoader in the training function.
    loss_fn: loss function
        nn loss function
    in_channels: int
        Feature dimension of sequence
    seq_len: int
        Length of sequence
    build_model: callable 
        build_model(config, in_channels, seq_len) -> nn.Module, e.g. build_CNN

    cpus: int
        Number of CPUs allocated 
    gpus_per_trial: float
        Allocated GPUs

    Returns
    ---
    a trainable object that outilnes what resources and data are passed into a training method.
    '''

    return tune.with_resources(
        tune.with_parameters(
            train_tune,
            train_ds = train_ds, val_ds = val_ds,
            loss_fn = loss_fn, 
            in_channels=in_channels, 
            seq_len=seq_len,
            build_model=build_model, 
        ),
        {"cpu": cpus, "gpu": gpus_per_trial},
    )

 
#======General utilities for model building, loading, etc.===========#

def get_data_files(path):
    '''
    Returns all data files ending with .pkl 
    e.g. hbond_wn_4.pkl 
    but not, trajectory_log.pkl
    Note: this will not work for by-protein features such as radius of gyration
    #TODO: how to get to work for by-protein features such as radius of gyration? 
    '''
    directory = Path(path)
    pattern = re.compile(r'\d+\.pkl$')

    data_files = [f for f in directory.glob('*.pkl') if pattern.search(f.name)]
    return data_files 


def load_file(filepath: str):
    '''
    Load data file.
    Supports pickle and numpy objects saved with .pkl or .npy file extensions.
    Example of a data file name (by-residue): 'rmsf_ca_100.pkl'

    Parameters
    ---
    filepath (str):
        Location of the data file

    Returns
    ---
    data: dict or np array
        Returns data in the form of a dictionary, or a numpy array, depending on the input
    file.stem: str
        Here, this is the stem of the file, which is the equivalent of the feature name e.g. rmsf_ca_100
    '''
    file = Path(filepath)
    if file.exists():
        if filepath.endswith('.pkl'):
            with open(file, 'rb') as f:
                data = pickle.load(f)
        elif filepath.endswith('.npy'):
            data = np.load(file)
        else:
            print(f'File extension not recognized as .pkl or .npy: {file}', flush=True)
            return None
        return data
    else:
        print(f'No file found at {filepath}')
        return None

def save_model(model, outdir, name, metadata):
    '''
    Saves model weights and metadata. 
    Will skip saving a file if it already exists (no overwrite). 
    
    Parameters
    ---
    model: nn.Module
        trained model. 
    outdir: str
        Directory where models are stored 
    name: str
        Feature name for models/metadata, e.g. feature1
    metadata: dict
        Any additional data, such as sequence featurizer used, sequence length, hyperparametres, the checkpoint location it was built from 
    
    Returns
    ---
    model
        <stem>.pt with model hyperparameters and weights
    json
        Saves <stem>.json file with 
    model_dict: dict
        Saves out a dictionary with keys: 'state_dict' and 'metadata'
    '''
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / f'{name}.pt'
    meta_path = outdir / f'{name}.json'

    if model_path.exists() and meta_path.exists():
       print(f'Skipping save: {name} already exists in {outdir}')
       return None
    
    metadata = {**metadata, 'date': datetime.datetime.now().isoformat()}
    torch.save(model.state_dict(), model_path)
    (meta_path).write_text(json.dumps(metadata, indent=2, default=str))

def load_metadata(outdir, name):
    '''
    Loads metadata json file

    Parameters
    ---
    outdir: strs
        Directory for stored metadata
    name: str
        Feature/file name 
    
    Returns
    ---
    metadata: dict

    '''
    file = Path(outdir) / f'{name}.json'
    metadata = json.loads(file.read_text())
    return metadata

def load_model(outdir, name, build_model, DEVICE='cpu'):
    '''
    Loads previously trained and saved model.
    Includes hyperparameters and model weights.
    
    Parameters 
    ---
    outdir: str
        Directory where the model checkpoint is stored. 
    name: str
        Feature or model name.
    build_model: callable
        A wrapper for building a model architecture, e.g. build_CNN.
        Takes in config dict, input_channels (seq featurization length), and seq_len (sequence length).
        The latter two are taken from the metadata.
    
    Returns
    ---
    model
        Saved pre-trained model
    metadata
        Metadata around the model training 
    '''
    metadata = load_metadata(outdir, name)
    config = metadata.get('model_hp', metadata.get('hp')) 

    model = build_model(config, metadata['in_channels'], metadata['seq_len']).to(DEVICE)
    
    state = torch.load(Path(outdir) / f'{name}.pt', map_location=DEVICE)
    model.load_state_dict(state)

    return model, metadata 

def split_config(config, train_keys):
    '''
    splits parameters from config file into model-architecture specific and training-specific parameters.
    
    Parameters
    ---
    config: dict
        dictionary of hyperparameters for a given model architecture
    train_keys: dict
        Any key that is training-specific, e.g. lr or batch_size
    '''
    model_param = {key: value for key, value in config.items() if key not in train_keys}
    train_param = {key: value for key, value in config.items() if key in train_keys}

    return model_param, train_param 

def plot_history(history, path):
    '''
    Plot and save train and validation loss over epochs
    '''
    train_loss, val_loss = zip(*history)
    plt.figure(figsize=(5, 3.5))
    plt.plot(train_loss, label='train')
    plt.plot(val_loss, label='val')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def train_new_label(split_dir, train_ds, val_ds, random_seed, metadata, outdir, label_name, loss_fn, build_model, optimizer='Adam', patience=10, min_delta=0.05, max_epochs=200, DEVICE=None):
    '''
    Series of methods for training a new label.
    This method loads previously tuned model parameters, and trains a model with those parameters on a new dataset/label/feature.
    This method saves the trained model (.pt), training metadata (.json), and a plot of train/val loss (.png).
    
    Parameters
    ---
    split_dir: str
        Location where the train/val splits are located 
    train_ds: Dataset
        training Dataset object
    val_ds: Dataset
        validation Dataset object
    random_seed: int
        A random seed for determining training data shuffling
    metadata: dict
        Metadata from a previously trained or tuned model 
    outdir: str
        Location to save trained model
    label_name: str
        Name of label (e.g. hbond_wn_23)
    loss_fn: nn.loss 
        Torch nn loss function, e.g. MSELoss()
    build_model: callable
        build_model(config, in_channels, seq_len) -> nn.Module, e.g. build_CNN
    optimizer: str
        Type of optimizer. Must be a valid Torch optimizer. Default is "Adam"
    patience: int
        Number of non-improving epochs during training
    min_delta: float
        Minimum change to count as improvement. A min_delta of 0 will count any decrease in loss as an improvement. Default=0.05.
    max_epochs: int
        Max number of training epochs
    DEVICE: str
        Directs torch to the hardware component to store tensor data and perform linear algebra. E.g. 'cuda' or 'cpu'      

    Returns
    ---
    new_metadata: dict
        Information related to model architecture, training, data splits, and computational resources. 
    Saves the trained model to outdir. 
    Saves train/validation loss plots to outdir. 

    '''
    DEVICE = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")

    lr = metadata['train_hp']['lr']
    batch_size = metadata['train_hp']['batch_size']

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model = build_model(metadata['model_hp'], metadata['in_channels'], metadata['seq_len'])

    #create filename for save_path for train() 
    best_path = outdir / f'{label_name}_best_tmp.pt'
    history = train(train_ds, val_ds, batch_size, model, loss_fn, lr, max_epochs, save_path=str(best_path), optimizer=optimizer, patience=patience, min_delta=min_delta, DEVICE=DEVICE) #model will keep training, but train returns weights at best epoch
    print(f'History: {history}')
    
    model.load_state_dict(torch.load(best_path, map_location=DEVICE)) #update model weights to reflect the best epoch 
    os.remove(best_path) #can get rid of this file now that the model weights are updated 

    val_data = [v for _, v in history] #history returns list of tuples: (train, val)
    best_epoch = int(np.argmin(val_data)) + 1 

    new_metadata = {
        'status': 'trained',
        'label': label_name, 
        #architecture
        'architecture': getattr(build_model, '__name__', str(build_model)),
        'tuned_model': metadata['file_location'],
        'model_hp': metadata['model_hp'],
        'in_channels': metadata['in_channels'],
        'seq_len': metadata['seq_len'],
        'featurizer': metadata['featurizer'],
        'optimizer': optimizer, 
        #training info
        'train_hp': metadata['train_hp'],
        'loss_fn': type(loss_fn).__name__, #return str
        'patience': patience,
        'min_delta': min_delta, 
        'max_epochs': max_epochs,
        'epochs_run': len(history),
        'best_epoch': best_epoch, 
        'best_val_loss': float(min(val_data)), 
        'history': history, 
        #data info
        'n_train': len(train_ds),
        'n_val': len(val_ds), 
        'split_location': split_dir, 
        #other info
        'device': str(DEVICE),
        'torch_version': torch.__version__,
    }

    save_model(model, outdir, label_name, new_metadata)
    plot_history(history, outdir / f'{label_name}_loss.png')
    return new_metadata 
    