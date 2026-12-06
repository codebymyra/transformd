'''
Hyperparameter tuning and training for by-feature CNNs.
1-D convolutional neural network

Contains all the things needed for a CNN but actual invocation exists in an ABC
'''

from functools import partial 
import pickle
import os 
import tempfile
import numpy as np
import torch
from torch.utils.data import random_split, Dataset, DataLoader 
import torch.nn as nn
import torch.optim as optim 
from pathlib import Path
import datetime
import glob 
import re 
import json
import matplotlib.pyplot as plt
from transformd.models import sequence_featurizer
from transformd.infrastructure import factory
#from . import sequence_featurizer #need to do this for test package. How to do relative file paths? 

# New: imports for Ray Tune
import ray
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler



#get_datasets (train, test, val)
#data now: individual pickle files with dict format: {seq: label}
#pytorch 1d cnn intput shape: (N, Cin, Lin) or (Cin, Lin) where N = batch size, C = number of channels (embedding dim for a given sequence?), L = length of sequence
#invoke factory that invokes appropriate sequence featurizer.
#save some kind of log with model parameters, which features were run, time, etc.



class CNNDataset(Dataset):
   '''
   Create a Dataset class. PyTorch loaders expect a Dataset object as input with __getitem__ and __len__ methods.
   This specific class takes in data in the form of a dictionary, with examples: labels.

   Parameters
   ---
   data: dict
      example - label data where the keys are sequences and values are labels
   featurize: Sequence Featurizer of choice. This should be a Sequence Featurizer object. 
   '''
   def __init__(self, data: dict, featurize):
      self.examples = list(data.keys())
      self.labels = list(data.values())
      self.featurize = featurize #pass an instance of a class 
      print(self.featurize, type(self.featurize))

   def __len__(self):
      return len(self.examples)

   def __getitem__(self, index):
      '''
      Returns a single example and corresponding label from the dataset.
      PyTorch expects these to be tensors.
      '''
      example = self.examples[index]
      example = self.featurize(example)
      label = torch.tensor(self.labels[index], dtype=torch.float32)

      return example, label


#featurizer = sequence_featurizer.Physicochemical()
#test_dict = {'A': 1, 'N': 2, 'T': 3, 'K': 4}
#test_cnn = CNNDataset(test_dict, featurizer)
#print(test_cnn.__getitem__(0))





def shuffle_and_split(data: dict, featurize: str, val_split: int, test_split: int, seed: int):
   '''
   Given a dataset, randomly shuffle based on the split percentage and save out train, validation, and test sets.
   Datasets are saved as torch tensors.
   This is only done once per model training.

   Parameters
   ---
   data: dict
      Dictionary of sequence-label pairs.
      Will be converted to a Torch Dataset object.
   featurize: str
      Type of featurization from sequence_featurizer. 
   val_split: int
      Percent that should be reserved for validation data.
   test_split: int
      Percent that should be reserved for test data.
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
   torch_data = CNNDataset(data, featurize)

   #split into train, validation, and test sets 
   generator = torch.Generator().manual_seed(seed) #todo: change to random eventually
   train_ds, val_ds, test_ds = random_split(torch_data, [1 - val_split - test_split, val_split, test_split], generator=generator)

   #train_data = DataLoader(train_ds, batch_size, shuffle=True)
   #val_data = DataLoader(val_ds, batch_size, shuffle=True)
   #test_data = DataLoader(test_ds, batch_size, shuffle=True)

   #I also probably need to get the embedding dimension here 
   #return as (batch, seq_len, features)
   return train_ds, val_ds, test_ds

class SimpleCNN(nn.Module):
   '''
   Set a simple CNN for testing
   '''
   def __init__(self, in_channels):
      super().__init__()
      self.features = nn.Sequential(
         nn.Conv1d(in_channels, out_channels=64, kernel_size=2, stride=1), nn.LeakyReLU(),
         nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1), nn.LeakyReLU(),
      )

      self.head = nn.Sequential(
         nn.Flatten(),
         nn.LazyLinear(50),
         nn.LeakyReLU(),
         nn.Dropout(0.2),
         nn.Linear(50, 1),
      )

   def forward(self, x):
      x = x.permute(0,2,1)
      x = self.features(x)
      out = self.head(x)
      return out.squeeze(-1)

#test without changing model weights
#model = SimpleCNN(in_channels=39)
#test_input = torch.randn(4, 20, 39) 
#predictions = model(test_input)
#print("Output shape:", predictions.shape)
#print("Predictions:", predictions)

#pytorch 1d cnn intput shape: (N, Cin, Lin) or (Cin, Lin) where N = batch size, C = number of channels (embedding dim for a given sequence?), L = length of sequence
class ConfigurableCNN(nn.Module):
   '''
   1D CNN for processing sequences. 
   
   Parameters
   ---
   Pre-featurized sequence tensors of shape (batch, length, feature_dim). This class will convert to the expected (batch, feature_dim, length).
   '''
   def __init__(self,
                in_channels: int, #from featurizer.feature_dim
                seq_len: int, #seq length
                num_layers: int, #1, 2, 3, 4
                num_filters: int, #Num features. 16, 32, 64, 128
                kernel_size: int, #Scanning window. 3, 5, 7
                dense_dim: int, #16, 32, 64, 128
                dropout: float, #0 to 0.5 increments of 0.1
                filter_scaling: str="double", #double filter or constant e.g. 32>64>128 or 32>32>32
                pooling_type: str = "flatten", #max pooling vs. flatten. Will require different math for input to dense layer
   ):
      super().__init__()
      self.pooling_type = pooling_type 

      #convoltuion layers
      #use ModuleList to create flexible number of conv1d layers
      self.conv_layers = nn.ModuleList()
      #self.bn_layers = nn.ModuleList()
      current_in_channels = in_channels #start with embedding feature_dim, then change to num_filters

      for i in range(num_layers):
         if filter_scaling == "double":
            print('doudbles')
            current_out = num_filters * (2 ** i)
         else:
            current_out = num_filters

         self.conv_layers.append(
            nn.Sequential(
               nn.Conv1d(
                  in_channels=current_in_channels,
                  out_channels=current_out,
                  kernel_size=kernel_size,
                  #padding?
               ),
               #batch norm? 
               #nn.BatchNorm1d(current_out)
               nn.LeakyReLU()
            ) 
         )
         #change next layer input to previous layer output
         current_in_channels = current_out

      #get final number of channels 
      final_channels = current_in_channels 

      #Pooling vs. flattening 
      if self.pooling_type == "max_pool":
         self.pool = nn.AdaptiveMaxPool1d(1) #figures out kernel size and stride on its own, collapses to 1
         linear_features = final_channels #num features for final dense layer
         #print('Max pool:', linear_features)
      elif self.pooling_type == "flatten":
         self.pool = nn.Identity()
         linear_features = final_channels * seq_len
         #print('Flatten:', linear_features)
      

      #Dense layer 
      self.head = nn.Sequential(
         nn.Flatten(),
         nn.LazyLinear(dense_dim), #automatically calculates the correct input dim 
         nn.LeakyReLU(), #hard coded for now, could change
         nn.Dropout(dropout),
         nn.Linear(dense_dim, 1) #linear output 1 value 
      )

   def forward(self, x: torch.Tensor): #actually passes data through model
      #permute data from (batch, seq_len, features) to (batch, features, seq_len)
      x = x.permute(0, 2, 1) #(batch, features, seq_len)
      for layer in self.conv_layers:
         x = layer(x) #(batch, filter, seq_len)

      x = self.pool(x) #(batch, filter) or (batch, filter * seq_len)
      out = self.head(x) #(batch, 1)
      return out.squeeze(-1) #(batch,)

#model = ConfigurableCNN(in_channels=39, seq_len=20, num_layers=1, num_filters=32, kernel_size=3, dense_dim=64, dropout=0.2, filter_scaling="double", pooling_type="flatten")
#toy_train= torch.randn(4, 20, 39) 
#toy_test = torch.randn(2, 20, 39)
#predictions = model(test_input)
#print("Output shape:", predictions.shape)
#print("Predictions:", predictions)

#optimizer = torch.optim.Adam(model.parameters(), lr=0.01) #want to test multiple learning rates 
#loss = nn.MSELoss()

class EarlyStopper:
   '''
   Implement early stopping during training
   '''
   def __init__(self, patience=1, min_delta=0):
      self.patience = patience
      self.min_delta = min_delta
      self.counter = 0
      self.min_validation_loss = float('inf')

   def early_stop(self, validation_loss):
      if validation_loss < self.min_validation_loss:
         self.min_validation_loss = validation_loss
         self.counter=0
      elif validation_loss > (self.min_validation_loss + self.min_delta):
         self.counter += 1
         if self.counter >= self.patience:
            return True
      return False

def train_one_epoch(dataloader, model, optimizer, loss_fn, DEVICE):
   '''
   Runs one single training epoch. 

   Parameters
   ---
   dataloader: DataLoader
      Tensor DataLoader object containing training data. 
   model: Model class object 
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

@torch.no_grad #disable gradient/weight updating 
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
   optim = opt(model.parameters(), lr=lr)

   #optimizer = torch.optim.Adam(model.parameters(), lr=lr) #hard code adam optimizer 

   history = [] #keep track of training history 
   best_val = float("inf") #infinity to start with loss 
   #TODO: how to implement early stopping? 
   early_stopper = EarlyStopper(patience, min_delta) if patience is not None else None 
   for epoch in range(epochs):
      print('Train loader:', type(train_loader))
      train_loss = train_one_epoch(train_loader, model, optim, loss_fn, DEVICE)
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


def build_CNN(config, in_channels, seq_len):
   '''
   Returns a CNN model architecture in line with ConfigurableCNN.
   
   Parameters
   ---
   config: dict
      Variables to configure within the model
   in_channels: int
      Featurizer dimension
   seq_len: int
      Sequence length
      
   Returns
   ---
   model: ConfigureableCNN
      An instance of a ConfigureableCNN model class to be passed into other functions, like train_tune.
   '''
   model = ConfigurableCNN(
         in_channels=in_channels,
         seq_len=seq_len,
         num_layers=config['num_layers'],
         num_filters=config['num_filters'],
         kernel_size=config['kernel_size'],
         dense_dim=config['dense_dim'],
         dropout=config['dropout'],
         filter_scaling=config['filter_scaling'],
         pooling_type=config['pooling_type']
      )
   return model 


#----Ray Tune Implementation----#
def train_tune(config, train_ds, val_ds, in_channels, seq_len, loss_fn):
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

   Returns
   ---
   Checkpoint files for the best model found. 
   '''
   device = "cuda" if torch.cuda.is_available() else "cpu" #maybe pass in explicit DEVICE variable? 

   train_loader = DataLoader(train_ds, config['batch_size'], shuffle=True)
   val_loader = DataLoader(val_ds, config['batch_size'], shuffle=True)

   #instantiate model
   #TODO: can I move this outside so that I can have one tuning function with a variety of model architectures? 
   model = ConfigurableCNN(
            in_channels=in_channels,
            seq_len=seq_len,
            num_layers=config['num_layers'],
            num_filters=config['num_filters'],
            kernel_size=config['kernel_size'],
            dense_dim=config['dense_dim'],
            dropout=config['dropout'],
            filter_scaling=config['filter_scaling'],
            pooling_type=config['pooling_type']
         ).to(device)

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

def trainable(train_ds, val_ds, loss_fn, in_channels, seq_len, cpus=1, gpus_per_trial=0):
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
         in_channels=in_channels, seq_len=seq_len,
      ),
      {"cpu": cpus, "gpu": gpus_per_trial},
   )

 
#======General utilities for model building, loading, etc.===========#

def get_data_files(path):
   '''
   Returns all data files ending with .pkl or .npy that end in a number for now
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
    Saves model weights, hyperparameters, and metadata. 
    Will skip saving a file if it already exists (no overwrite). 
    
    Parameters
    ---
    model: Torch model.pt
        trained model weights. 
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

def load_model(outdir, name, build_model):
   '''
   Loads previously trained and saved model.
   Includes hyperparameters and model weights.
   
   Parameters 
   ---
   outdir: str
      Directory where the model checkpoint is stored. 
   name: str
      Feature or model name.
   build_model: str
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
   model = build_model(in_channels=metadata['in_channels'], seq_len=metadata['seq_len'], **metadata['hp'])
   
   state = torch.load(Path(outdir) / f'{name}.pt').cpu()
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

def train_new_label(split_dir, train_ds, val_ds, random_seed, metadata, outdir, label_name, loss_fn, optimizer='Adam', patience=10, min_delta=0.05, max_epochs=200, DEVICE=None):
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

   model = build_CNN(metadata['model_hp'], in_channels=metadata['in_channels'], seq_len=metadata['seq_len'])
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
   
'''
   save_model(model, outdir, label)



model = def build_CNN(config, in_channels, seq_len):
history = def train(train_ds, val_ds, batch_size, model, loss_fn, lr, epochs, save_path: str, patience=None, min_delta=None, DEVICE=None): #TODO: min_delta...should be adjusted per feature? Depending on label? 
def save_model(model, outdir, name, metadata): 
val_loss = def eval_model(dataloader, model, loss_fn, DEVICE):
test_loss = def eval_model(dataloader, model, loss_fn, DEVICE):
def plot_history(history, path):
'''

'''
build_model
train_model
optimize_model
record_model_parameters
save_model
load_model
inference
'''

