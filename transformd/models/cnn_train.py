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

from transformd.models import sequence_featurizer, cnn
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
featurizer = 'physicochemical'
val_split = 0.1
test_split = 0.0
seed = 5
outdir = '/jumbo/burginlab/myra/09_transformer/flip2_isEE/nucb/5omt/6.ml-testing/saved' #place to save models
tuning_dir = '/jumbo/burginlab/myra/09_transformer/flip2_isEE/nucb/5omt/6.ml-testing' #place where ray tune stuff gets dumped 
data_path = '/jumbo/burginlab/myra/transformd/transformd/data' #location of feature data 
model_tuned = 'best_tuned' #name of the best tuned model parameters 
metric, objective = 'val_loss', 'min'
train_label = 'hbond_bh_59'


loss = nn.MSELoss()
tune_dict = cnn.load_file(f'/jumbo/burginlab/myra/transformd/transformd/data/{label_name}.pkl')
featurizer = factory.sequence_featurizer_factory(featurizer)
feature_dim = featurizer.feature_dim  
print('Feature dimensions:', feature_dim)
#dataset = cnn.CNNDataset(dummy_dict, featurizer)

#=====Tuning Block======#
#only run if a tuned model does not exist yet 
if (Path(outdir) / f'{model_tuned}.pt').is_file():
    print(f'A tuned model already exists for {label_name} in {outdir}. Skipping tuning.', flush=True)
if not (Path(outdir) / f'{model_tuned}.pt').is_file(): 
    print(f'Performing hyperparameter tuning on {label_name}', flush=True)
    #load dataset 
    train, val, test = cnn.shuffle_and_split(tune_dict, featurizer, val_split=val_split, test_split=test_split, seed=seed)
    for name, split in {'train': train, 'validation': val, 'test': test}.items(): 
        np.save(Path(outdir) / f'{name}_tune.npy', split.dataset.examples) #saves lists 

    #HP tune 
    search_space = {
        'lr': tune.choice([1e-4, 1e-3, 1e-2]), # 0.0001, 0.001, 0.01
        'batch_size': tune.choice([8, 16, 32, 64]),
        'num_layers': tune.choice([1,2,3,4]),
        'num_filters': tune.choice([16, 32, 64, 128]),
        'kernel_size': tune.choice([3, 5, 7]),
        'dense_dim': tune.choice([16, 32, 64, 128]),
        'dropout': tune.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
        'filter_scaling': tune.choice(['double', 'constant']),
        'pooling_type': tune.choice(['flatten', 'max_pool']),
        'epochs': 10 
    }
 
    #checkpoints are saved for every configuration that is tested 
    #TODO: need to submit training and tuning as batch jobs. 

    tuner = tune.Tuner(cnn.trainable(train, val, loss, feature_dim, seq_len), 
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

    train_keys = {'lr', 'batch_size', 'epochs'} #parameters that are part of training but not in model architecture 
    checkpoint_name = 'state.pt'

    #separate model parameters and training parameters for building model 
    model_param, train_param = cnn.split_config(best_result.config, train_keys)
    model = cnn.build_CNN(model_param, in_channels=feature_dim, seq_len=seq_len)
    model.load_state_dict(state['model'])

    #save best tuned checkpoint
    model_name = 'best_tuned'
    metadata = {
        'file_location': Path(outdir) / f'{model_name}.pt', 
        'status': 'tuned',
        'label': label_name,
        'model_hp': model_param,
        'train_hp': train_param,
        'loss_fn': loss, 
        'in_channels': feature_dim,
        'seq_len': seq_len,
        'featurizer': featurizer,
        'data_split_location': outdir,
        'tune_val_loss': float(best_result.metrics['val_loss']),
        'random_seed': seed,
    }
    cnn.save_model(model, outdir, model_name, metadata)

#======post-tuning feature training=====#
#TODO: this training part needs to be executed one per slurm job. So, there needs to be somewhere else with a loop that gets all the feature data files, and executes this training function on each file. How to pass in the label? Probably in the main loop.
if(Path(outdir) / {train_label}.pkl).file_exists():
    print(f'This model has already been trained.')
else:
    print(f'Model being trained on {train_label}')
    train_dict = cnn.load_file(f'{data_path}/{train_label}.pkl')
    train_ds, val_ds, test_ds = cnn.shuffle_and_split(train_dict, featurizer, val_split=val_split, test_split=test_split, seed=seed )

    #train a model using tuned 
    if metadata is None: #load previously tuned metadata if not in memory
        model_name = 'best_tuned' #TODO: fix this at some point, it's fragile
        with open((outdir / f'{model_name}.json'), encoding='utf-8') as f:
                metadata = json.load(f)

    #save models and train/val loss plots 
    new_metadata = cnn.train_new_label(split_dir=outdir, train_ds=train, val_ds=val, random_seed=seed, metadata=metadata, outdir=(Path(outdir) / 'trained'), label_name=label_name, loss_fn=loss, optimizer='Adam', patience=10, min_delta=0.0, max_epochs=10) #add device?


#inference
#load model if not yet loaded
#generate random sequences
#generate predictions using loaded model 
#save sequence - prediction pairs 
#if a test set, get accuracy/plot pearson R correlation coefficient 

