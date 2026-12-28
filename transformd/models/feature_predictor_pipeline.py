'''
Pipeline for running hyperparameter optimization and training one or more CNNs. 

'''

'''
load_data
featurize_data()
convert_to_dataset_object()
get_data_splits

#training
train_model 
save_best_and_worst_model
record_model_parameters

#inference
load_best_model
generate_predictions
plot_predictions 
'''

from transformd.models import model_utilities as model_utils 
import torch
import torch.nn as nn 
from transformd.infrastructure import factory 
from ray import tune
import matplotlib.pyplot as plt
import os
import ray
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler
import datetime
from pathlib import Path
import numpy as np
import json

#workflow:
#load data
#for a given model architecture: 
    #define loss function
    #define search space 
    #start HP tuning
    #save best and worst models? plot? 
    #load best model
    #train best model
    #save best trained model
    #plot and save val and loss 
    #run inference on test data
    #save inference results (e.g. input, prediction) -> for use in downstream models 
    #plot and save accuracy, pearson R 

#user- or process-specified 
wt_seq = 'ARYDDVLYFPASRYPETGAHISDAIKAGHADVCTIERSGADKRRQESLKGIPTKPGFDRDEWPMAMCEEGGKGASVRYVSSSDNRGAGSWVGNRLNGYADGTRILFIVQ'
seq_len = len(wt_seq) 
label_name = 'hbond_bh_59'
architecture = 'CNN'
featurizer_name = 'physicochemical'
val_split = 0.1
test_split = 0.0
seed = 5
outdir = '/jumbo/burginlab/myra/09_transformer/flip2_isEE/nucb/5omt/6.ml-testing/saved' #place to save models
tuning_dir = '/jumbo/burginlab/myra/09_transformer/flip2_isEE/nucb/5omt/6.ml-testing' #place where ray tune stuff gets dumped 
data_path = '/jumbo/burginlab/myra/transformd/transformd/data' #location of feature data 
model_tuned = f'best_tuned_{architecture}' #name of the best tuned model parameters 
tune_epochs = 10
metric, objective = 'val_loss', 'min'
train_label = 'hbond_bh_59'


loss = nn.MSELoss()
model_architecture = factory.feature_predictor_factory(architecture) #dictionary with keys: 'build', 'dataset', 'search_space' (for ray tune), 'train_keys'
tune_dict = model_utils.load_file(f'{data_path}/{label_name}.pkl') 

metadata = None
featurizer = factory.sequence_featurizer_factory(featurizer_name)
feature_dim = featurizer.feature_dim  
print('Feature dimensions:', feature_dim)
#dataset = cnn.CNNDataset(dummy_dict, featurizer)

#=====Tuning Block======#
#only run if a tuned model does not exist yet 
if (Path(outdir) / f'{model_tuned}.pt').is_file():
    print(f'A tuned model already exists for {label_name} in {outdir}. Skipping tuning.', flush=True)
else:
    Path(outdir).mkdir(parents=True, exist_ok=True)
    print(f'Performing hyperparameter tuning on {label_name}', flush=True)
    #load dataset 
    train, val, test = model_utils.shuffle_and_split(tune_dict, model_architecture['dataset'], featurizer, val_split=val_split, test_split=test_split, seed=seed)


    for name, split in {'train': train, 'validation': val, 'test': test}.items(): 
        np.save(Path(outdir) / f'{name}_tune.npy', [split.dataset.examples[i] for i in split.indices]) #saves lists 

    #checkpoints are saved for every configuration that is tested 
    #TODO: need to submit training and tuning as batch jobs. 



    search_space = {**model_architecture['search_space'], 'epochs': tune_epochs}
    tuner = tune.Tuner(model_utils.trainable(train, val, loss, feature_dim, seq_len, build_model=model_architecture['build']), 
                    param_space=search_space,
                    tune_config=tune.TuneConfig(
                        num_samples=20,
                        scheduler=ASHAScheduler(metric=metric, mode=objective)
                    ),
                    run_config=tune.RunConfig(
                        storage_path=os.path.abspath(tuning_dir)
                    ),
                    )
    results = tuner.fit() #returns array with tuner results

    best_result = results.get_best_result(metric=metric, mode=objective)
    best_checkpoint = best_result.checkpoint #this is just the directory with parameters from the best result
    print(f'The best parameters found are: {best_checkpoint}')
    #directory should contain information about the time/date, the sequence featurizer, the architecture
    #save best checkpoint, sequence splits, sequence featurizer, model parameters, train/val loss, date and time 
    #one-time loading of best tuned parameters 

    #load best checkpoint from tuning
    with best_result.checkpoint.as_directory() as d:
        state = torch.load(os.path.join(d, 'state.pt'), map_location='cpu')

    train_keys = model_architecture['train_keys'] #parameters that are part of training but not in model architecture 
    checkpoint_name = 'state.pt'

    #separate model parameters and training parameters for building model 
    model_param, train_param = model_utils.split_config(best_result.config, train_keys)
    model = model_architecture['build'](model_param, in_channels=feature_dim, seq_len=seq_len)
    model.load_state_dict(state['model'])

    #save best tuned checkpoint
    model_name = model_tuned
    metadata = {
        'file_location': Path(outdir) / f'{model_name}.pt', 
        'status': 'tuned',
        'label': label_name,
        'architecture': architecture, 
        'model_hp': model_param,
        'train_hp': train_param,
        'loss_fn': type(loss).__name__, 
        'in_channels': feature_dim,
        'seq_len': seq_len,
        'featurizer': featurizer_name,
        'data_split_location': outdir,
        'tune_val_loss': float(best_result.metrics['val_loss']),
        'random_seed': seed,
    }
    model_utils.save_model(model, outdir, model_name, metadata)

#======post-tuning feature training=====#
#TODO: this training part needs to be executed one per slurm job. So, there needs to be somewhere else with a loop that gets all the feature data files, and executes this training function on each file. How to pass in the label? Probably in the main loop.

trained_dir = Path(outdir) / 'trained' / architecture
if (trained_dir / f'{train_label}.pt').is_file():
    print(f'A model has already been trained on {train_label}.')
else:
    print(f'Model being trained on {train_label}')
    train_dict = model_utils.load_file(f'{data_path}/{train_label}.pkl')
    train_ds, val_ds, test_ds = model_utils.shuffle_and_split(train_dict, model_architecture['dataset'], featurizer, val_split=val_split, test_split=test_split, seed=seed)


    #train a model using tuned 
    if metadata is None: #load previously tuned metadata if not in memory
        metadata = model_utils.load_metadata(outdir, model_tuned)

    #save models and train/val loss plots 
    new_metadata = model_utils.train_new_label(split_dir=outdir, train_ds=train_ds, val_ds=val_ds, random_seed=seed, metadata=metadata, outdir=trained_dir, label_name=train_label, loss_fn=loss, build_model=model_architecture['build'], optimizer='Adam', patience=10, min_delta=0.0, max_epochs=10) #add device?

#inference
#load model if not yet loaded
#generate random sequences
#generate predictions using loaded model 
#save sequence - prediction pairs 
#if a test set, get accuracy/plot pearson R correlation coefficient 

