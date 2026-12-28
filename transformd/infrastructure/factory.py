"""
From ATESA.
Factory script for obtaining the desired interfaces from the various interface scripts.
"""

from transformd import mdengine
from transformd.models import sequence_featurizer, cnn 
from transformd.infrastructure import batchsystem

def mdengine_factory(mdengine_toolkit):
    """
    Factory function for MDEngines.

    Parameters
    ----------
    mdengine_toolkit : str
        Name of the MDEngine to invoke

    Returns
    -------
    mdengine : MDEngine
        Instance of an MDEngine adapter

    """

    mdengine_toolkits = {'amber': mdengine.AdaptAmber()
                         }

    if mdengine_toolkit not in mdengine_toolkits.keys():
        raise ValueError('unsupported MDEngine name: ' + mdengine_toolkit)

    return mdengine_toolkits[mdengine_toolkit]


def sequence_featurizer_factory(featurizer_toolkit):
    '''
    Factory function for Sequence Featurizers. 

    Parameters
    ---
    featurizer_toolkit: str
        Name of sequence featurizer to invoke
    
    Returns
    ---
    featurizer: Featurizer
        Instance of a sequence Featurizer adapter 
    '''

    featurizer_toolkits = {
        'onehot': sequence_featurizer.OneHot,
        'physicochemical': sequence_featurizer.Physicochemical,
        #add esm2 later
    }

    featurizer_toolkit = featurizer_toolkit.lower()

    if featurizer_toolkit not in featurizer_toolkits.keys():
        raise ValueError('unsupported sequence featurizer: ', featurizer_toolkit)

    return featurizer_toolkits[featurizer_toolkit]()

def feature_predictor_factory(feature_predictor_toolkit):
    '''
    Factory for model architectures for feature predictors.

    Parameters
        ---
        feature_predictor_toolkit: str
            Name of architecture to invoke, e.g. 'CNN'
        
        Returns
        ---
        architecture: dict
            build: function, build_model(config, in_channels, seq_len) --> nn.module
            dataset: Dataset class specific to model. Passed to model_utilities.shuffle_and_split
            search_space: Ray Tune search ranges
            train_keys: settings used for training (not building model)
    '''
    feature_predictor_toolkit = feature_predictor_toolkit.lower()

    feature_predictor_toolkits = {
        'cnn': {
            'build': cnn.build_CNN,
            'dataset': cnn.CNNDataset,
            'search_space': cnn.CNN_SEARCH_SPACE,
            'train_keys': cnn.CNN_TRAIN_KEYS,
        }
        #add other archtectures here 

    }

    if feature_predictor_toolkit not in feature_predictor_toolkits.keys():
        raise ValueError('unsupported feature prediction architecture: ' + feature_predictor_toolkit)

    return feature_predictor_toolkits[feature_predictor_toolkit]


def batchsystem_factory(batchsystem_toolkit):
    """
    From isEE_framework 

    Factory function for BatchSystems.

    Parameters
    ----------
    batchsystem_toolkit : str
        Name of the BatchSystem to invoke

    Returns
    -------
    batchsystem : BatchSystem
        Instance of a BatchSystem adapter

    """

    batchsystem_toolkit = batchsystem_toolkit.lower()

    batchsystem_toolkits = {'slurm': batchsystem.AdaptSlurm(),
                            'pbs': batchsystem.AdaptPBS(),
                            'torque': batchsystem.AdaptPBS()}   # torque and pbs are synonyms

    if batchsystem_toolkit not in batchsystem_toolkits.keys():
        raise ValueError('unsupported BatchSystem name: ' + batchsystem_toolkit)

    return batchsystem_toolkits[batchsystem_toolkit]


