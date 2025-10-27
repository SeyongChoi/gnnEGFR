from molgraph.chemistry import MolecularGraphEncoder
from molgraph.chemistry import Featurizer
from molgraph.chemistry import features

from molgraph.models import GradientActivationMapping
from molgraph.models import IntegratedSaliencyMapping

import tensorflow as tf

import numpy as np
import pandas as pd

np.set_printoptions(suppress=True)

atom_encoder = Featurizer([
    features.Symbol({'C', 'N', 'O'}, oov_size=1),
    features.Hybridization({'SP', 'SP2', 'SP3'}, oov_size=1),
    features.HydrogenDonor(),
    features.HydrogenAcceptor(),
    features.Hetero()
])

bond_encoder = Featurizer([
    features.BondType({'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'}),
    features.Rotatable()
])

mol_encoder = MolecularGraphEncoder(atom_encoder, bond_encoder, positional_encoding_dim=None)
path = tf.keras.utils.get_file(
    fname='esol.csv',
    origin='https://github.com/DarnellGranberry/MSK-ADD19/blob/master/esol.csv',
)

df = pd.read_csv(path)