'''
main.py
Framework for featurizing MD trajectories into downstream transformer task
Will plug into isEE.

This script handles featurization of MD trajectories for preparation for ML.
'''
from transformd import utilities
from transformd.infrastructure import factory
from transformd import database
from transformd import featurizer
from transformd import features
from transformd.infrastructure import configure
import sys
from isee_framework.main import Thread
import time


#user-defined variables
#TODO: how to get these to interface with isEE?

def main(settings):
    #TODO: add "if feature extraction" block 
    if 'feature-extraction' in settings.task_list:
        #get list of trajectories from working directory
        isee_working_dir = utilities.get_working_dir(settings.working_directory)
        traj_list= utilities.get_trajs_in_working_dir(isee_working_dir) #return list of tuples
        print(f'Found {len(traj_list)} trajectories in {isee_working_dir}.', flush=True)
        #create an MD engine object for loading trajectories
        mdengine = factory.mdengine_factory(settings.md_engine) #TODO: how to create an engine-specific object such as AdaptAmber? Oh. See factory.py in Atesa

        #create or open log file. should be dict
        #TODO: if this process is run by parallel workers, loading of the traj_log should happen newly for each trajectory rather than just once, probably.
        #TODO: the way i have it is that a trajectory with the same file name will only ever be processed once. Perhaps change based on sequences and not trajectory name?
        traj_log = utilities.load_or_create_log_for_traj(settings.log_directory)

        #loop through list of trajectories.
        #calculate features as needed
        for top, traj in traj_list:
            #print(f'Loading {top} and {traj}')
            features_to_run = utilities.get_features_for_traj(traj, traj_log, settings.features) #list
            if features_to_run == []:
                print(f'No features found for {traj}. Likely, they have already been calculated.')
                continue
            print(f'Running the following features for {traj}: {features_to_run}', flush=True)
            loaded = mdengine.load_trajectory(isee_working_dir, traj, top, expected_frames=settings.expected_frames, stride=settings.stride, mask=settings.mask)
            if loaded is None:
                print(f'Skipping {traj} and {top}')
                continue
            #print(loaded)
            seq, n_frames, n_res = features.get_traj_info(loaded)
            #print(f'Seq: {seq}, n_frames: {n_frames}, n_res: {n_res}')
            #TODO: assert the number of frames and residues based on user input? At least n_res by sequence length
            if n_frames == 0: 
                print(f'Error with loaded trajectory: {n_frames} found. Skipping.')
                continue
            if n_res == 0:
                print(f'Error with loaded trajectory: {n_res} residues. Skipping')
                continue

            #initialize features to add to log
            added_features = []
            #initialize Sequence Database object to hold feature arrays
            seq_db = database.SequenceDatabase(settings.md_data_directory)
            seq_db.load_pickle() #assigns dict to seq_db?
            #load feature dictionary to update
            feature_db = featurizer.ByFeatureDatabase(settings.feature_data_directory)
            #TODO: implement array database

            #calculate missing features
            #instantiate md feature calculator object
            md_calculator = features.MDFeatureCalculator()
            for feat_name in features_to_run:
                start = time.perf_counter()
                feature_arr = getattr(md_calculator, feat_name)(loaded)
                #update sequence database, feature dictionary, and added_feature list
                seq_db.add_data(seq, feat_name, feature_arr) #nested dictionary: {seq1: {feat1: [], feat2: []}, seq2: {feat1: [], feat2: []}}
                seq_db.save_pickle()
                feature_agg_arr = seq_db.aggregate_data(seq, feat_name) #returns single numpy array for a feature
                feature_db.add_individual_feature_data(feat_name, seq, feature_agg_arr) #from featurizer. saves individual feeature data files
                #added_features.append(feat_name) #todo: delete this later as it is redundant
                utilities.update_log_for_traj(traj, settings.log_directory, [feat_name])
                #TODO: how to add a timestamp to trajectory log? So I know if my features are up to date or not? 
                end = time.perf_counter()
                print(f'Elapsed time for {feat_name}: {end - start:.6f} seconds', flush=True)

    if 'train-feature-predictor' in settings.task_list: 
        #Load all datasets and features
        #Check whether a model has been trained yet on that dataset 
        #If not, go ahead and run the training thing 
        #how to submit that as a separate job? 
        print('training commencing')

    return f'Feature extraction completed.' #Exit Message. change when adding additional steps

 # Convert data to training format

 # Save training data somewhere
 # Featurize sequences

'''
 # Train CNNs
split_train_test_data
shuffle_data
featurize_sequence
train_models_per_residue

# Train transformer
generate_training_data(from cnn)
shuffle_training_data(from nucb dataset)
split_train_test_data
train_model
'''

# Downstream task

def run_main():
    #get settings namespace from config file and move into main
    #based on isEE
    try:
        working_directory = sys.argv[2]
    except IndexError:
        working_directory = ''
    settings = configure.configure(sys.argv[1], working_directory)
    exit_message = main(settings)
    print(exit_message)



if __name__ == "__main__":
    run_main()
