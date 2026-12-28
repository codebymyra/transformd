'''
Hyperparameter tuning and training for by-feature CNNs.
1-D convolutional neural network

Contains all the things needed for a CNN but actual invocation exists as part of the feature predictor pipeline. 
'''

import torch
from torch.utils.data import Dataset
import torch.nn as nn
from ray import tune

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
      else:
         raise ValueError(f'Unknown pooling_type: {pooling_type}')

      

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

# NEW: everything below is what the architecture lookup in factory.py reads.
# Settings that are used for training, not for building the model. Passed to split_config.
#======Lookup information for factory.py===========#
#These are settings that are used for training, but not for building the model. It is passed to split_config. 
CNN_TRAIN_KEYS = {'lr', 'batch_size', 'epochs'}
 
# Ray Tune search ranges for CNN. 'epochs' is added by the feature predictor pipeline. 
CNN_SEARCH_SPACE = {
   'lr': tune.choice([1e-4, 1e-3, 1e-2]), # 0.0001, 0.001, 0.01
   'batch_size': tune.choice([8, 16, 32, 64]),
   'num_layers': tune.choice([1, 2, 3, 4]),
   'num_filters': tune.choice([16, 32, 64, 128]),
   'kernel_size': tune.choice([3, 5, 7]),
   'dense_dim': tune.choice([16, 32, 64, 128]),
   'dropout': tune.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
   'filter_scaling': tune.choice(['double', 'constant']),
   'pooling_type': tune.choice(['flatten', 'max_pool']),
}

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

