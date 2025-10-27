import os
import copy
import shutil
import tempfile
import time
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from molgraph.chemistry import features
from molgraph.chemistry import Featurizer
from molgraph.chemistry import MolecularGraphEncoder

from tensorflow.keras import optimizers, regularizers
from molgraph.layers import GNNLayer, GCNConv, GATConv, GatedGCNConv, Readout
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint

from molgraph.models import GradientActivationMapping
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve, auc

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.random.set_seed(seed)

    return

def save_data(dataset, path_save_dir):
    """
    Save the dataset as .pkl format
    """
    with open(path_save_dir, 'wb') as fw:
        pickle.dump(dataset, fw)

    return

def load_pickle(path, fname):
    with open(path + fname, 'rb') as fr:
        data_dict = pickle.load(fr)

    return data_dict

def random_train_test_index(dataset, train_ratio = 0.7, test_ratio = 0.3, num_fold=None, k_fold=False):

    if k_fold == False:
        print(f'Get the train, test, val dataset index (w/o. K-fold) [train ratio: {train_ratio}, test ratio: {test_ratio}]')
        num_dataset = dataset.shape[0]
        num_train_set = int(num_dataset * train_ratio * 0.9)
        num_test_set = int(num_dataset * test_ratio)

        index_list = [i for i in range(num_dataset)]
        random.shuffle(index_list)

        train_index = index_list[:num_train_set]
        test_index = index_list[num_train_set:(num_train_set + num_test_set)]
        val_index = index_list[num_train_set + num_test_set:]

        return train_index, test_index, val_index

    else:
        if num_fold is None:
            raise ValueError(f"There is not the number of folding for data in 'num_fold' variable, num_fold={num_fold}")

        else:
            num_dataset = dataset.shape[0]
            test_ratio = 1 / num_fold
            train_ratio = 1 - (test_ratio)

            print(f'Get the train, test, val dataset index (w/. K-fold) [train ratio: {train_ratio}, test ratio: {test_ratio}]')
            num_train_set = int(num_dataset * train_ratio)
            num_test_set = int(num_dataset * test_ratio)

            train_index_dict = dict()
            test_index_dict = dict()
            val_index_dict = dict()

            index_list = [i for i in range(num_dataset)]
            random.shuffle(index_list)

            for k in range(num_fold):
                index_list_copy = copy.deepcopy(index_list)
                test_index_dict[f'{k + 1}_fold'] = index_list_copy[k * num_test_set : (k+1) * num_test_set]

                test_index_list_tmp = test_index_dict[f'{k + 1}_fold']
                for i in range(num_test_set):
                    index_list_copy.remove(test_index_list_tmp[i])

                random.shuffle(index_list_copy)

                train_index_dict[f'{k+1}_fold'] = index_list_copy[:int(num_train_set * 0.9)]
                val_index_dict[f'{k+1}_fold'] = index_list_copy[int(num_train_set):]

            for k_forward in range(num_fold):
                for k_backward in range(num_fold - k_forward):
                    check = test_index_dict['{}_fold'.format(k_forward + 1)] not in test_index_dict[
                        '{}_fold'.format(k_backward + 1)]
                    if check == False:
                        ValueError('There is error in k-fold index split')

            return train_index_dict, test_index_dict, val_index_dict

def split_train_test(dataset, train_index, test_index, val_index):

    train_set = [dataset[i] for i in train_index]
    test_set = [dataset[i] for i in test_index]
    val_set = [dataset[i] for i in val_index]

    train_set = np.array(train_set)
    test_set = np.array(test_set)
    val_set = np.array(val_set)

    return train_set, test_set, val_set

def build_model(**kwargs):

    x = tf.keras.layers.Input(type_spec=x_data_train.spec)
    if kwargs['MODEL'] == 'GNN':
        for num_layer in range(kwargs['GraphLayers']):

            if num_layer == 0:
                out = GNNLayer(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer+1}")(x)

            else:
                out = GNNLayer(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer+1}")(out)

    elif kwargs['MODEL'] == 'GCN':
        for num_layer in range(kwargs['GraphLayers']):

            if num_layer == 0:
                out = GCNConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(x)

            else:
                out = GCNConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(out)

    elif kwargs['MODEL'] == 'GAT':
        for num_layer in range(kwargs['GraphLayers']):

            if num_layer == 0:
                out = GATConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(x)

            else:
                out = GATConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(out)

    elif kwargs['MODEL'] == 'GatedGCN':
        for num_layer in range(kwargs['GraphLayers']):

            if num_layer == 0:
                out = GatedGCNConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(x)

            else:
                out = GatedGCNConv(units=kwargs['GraphNode'],
                               activation=kwargs['GraphActivation'],
                               kernel_initializer=kwargs['GraphWeightInit'],
                               kernel_regularizer=kwargs['GraphWeightRegular'],
                               dropout=kwargs['GraphDropout'],
                               name=f"{kwargs['MODEL']}_{num_layer + 1}")(out)

    out = Readout()(out)

    for num_layer in range(kwargs['FCLayers']):

        out = Dense(units=kwargs['FCNode'],
              activation=kwargs['FCActivation'],
              kernel_initializer=kwargs['FCWeightInit'],
              kernel_regularizer=kwargs['FCWeightRegular'],
              name=f'FC_{num_layer+1}')(out)

        if kwargs['FCDropout'] != 0.0:
            out = Dropout(rate=kwargs['FCDropout'],
                          name=f'FC_{num_layer+1}_dropout')(out)
    output = Dense(2,
          activation='softmax',
          name='Output')(out)

    model = tf.keras.Model(inputs=x, outputs=output)

    return model

def plot_cost(train_cost, val_cost, epochs):
    epoch = np.arange(epochs)
    plt.figure(figsize=(12, 8), dpi=300)
    plt.plot(epoch, train_cost, label='train', linewidth=3)
    plt.plot(epoch, val_cost, '--', label='val', linewidth=3)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    # plt.ylim(0, 1000)
    plt.xlabel('epochs', fontsize=25)
    plt.ylabel('cost', fontsize=25)
    plt.legend(fontsize=20)
    plt.tight_layout
    plt.show()

    return

def plot_acc(train_acc, val_acc, epochs):
    epoch = np.arange(epochs)
    plt.figure(figsize=(12, 8), dpi=300)
    plt.plot(epoch, train_acc, label='train', linewidth=3)
    plt.plot(epoch, val_acc, '--', label='val', linewidth=3)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    # plt.ylim(0, 1000)
    plt.xlabel('epochs', fontsize=25)
    plt.ylabel('Accuracy', fontsize=25)
    plt.legend(fontsize=20)
    plt.tight_layout
    plt.show()

    return


if __name__=='__main__':
    seed=123
    seed_everything(seed)

    # Conditions List
    IC50s = [1000]
    MODELS=['GCN', 'GAT', 'GatedGCN']
    L2_factor=[1e-3]
    LRs = [1e-3]
    Epochs = [1000]
    Batchs = [128]
    GraphLayers=[3]
    GraphNodes=[32]
    GraphWeightRegulars=[regularizers.l2(L2) for L2 in L2_factor]
    GraphDropout=[None]
    FCLayers=[3]
    FCNodes=[512]
    FCWeightRegular=[regularizers.l2(L2) for L2 in L2_factor]
    FCDropout=[0.0]

    # Make the Hyper Parameters
    hyper_params = []
    for model in MODELS:
        for lr in LRs:
            for epoch in Epochs:
                for batch in Batchs:
                    for graph_layer in GraphLayers:
                        for graph_node in GraphNodes:
                            for graph_regular in GraphWeightRegulars:
                                for graph_dropout in GraphDropout:
                                    for fc_layer in FCLayers:
                                        for fc_node in FCNodes:
                                            for fc_regular in FCWeightRegular:
                                                for fc_dropout in FCDropout:
                                                    hyper_param = {}
                                                    hyper_param['MODEL'] = model
                                                    hyper_param['lr'] = lr
                                                    hyper_param['epoch'] = epoch
                                                    hyper_param['batch'] = batch
                                                    hyper_param['GraphLayers'] = graph_layer
                                                    hyper_param['GraphNode'] = graph_node
                                                    hyper_param['GraphWeightRegular'] = graph_regular
                                                    hyper_param['GraphDropout'] = graph_dropout
                                                    hyper_param['FCLayers'] = fc_layer
                                                    hyper_param['FCNode'] = fc_node
                                                    hyper_param['FCWeightRegular'] = fc_regular
                                                    hyper_param['FCDropout'] = fc_dropout

                                                    hyper_params.append(hyper_param)

    # Train according to IC50
    for IC50 in IC50s:
        print('**********************************************************************')
        print(f'*                            {IC50}nM                               *')
        print('**********************************************************************')
        # Read the dataset
        path_EGFR = f'../EGFR_inhibit_{IC50}nM.csv'
        df = pd.read_csv(path_EGFR)

        # Setting to encode atomic/bond feature conditions
        atom_encoder = Featurizer([
            features.Symbol(),      # element
            features.Degree(),      # the number of direct bonds for each heavy atom
            features.TotalNumHs(),  # the number of Hs on each heavy atom
            features.Ring()         # Ring or not
        ])
        bond_encoder = Featurizer([
            features.BondType(),    # bond type
            features.Ring()         # Ring or not
        ])

        mol_encoder = MolecularGraphEncoder(atom_encoder=atom_encoder,
                                            bond_encoder=bond_encoder)

        # Make the input & output from DataFrame
        x, y = df['SMILES'].values, df[f'inhibit_{IC50}nM'].values
        y = tf.keras.utils.to_categorical(y, num_classes=2)

        # Split the train/test dataset randomly
        train_index, test_index, val_index = random_train_test_index(dataset=x,
                                                                     train_ratio=0.7,
                                                                     test_ratio=0.3)

        save_data(train_index, f'../{IC50}nM_train_index.pkl')
        save_data(test_index, f'../{IC50}nM_test_index.pkl')
        save_data(val_index, f'../{IC50}nM_val_index.pkl')

        x_train, x_test, x_val = split_train_test(x, train_index, test_index, val_index)
        y_train, y_test, y_val = split_train_test(y, train_index, test_index, val_index)

        x_data_train, x_data_test, x_data_val = mol_encoder(x_train), mol_encoder(x_test), mol_encoder(x_val)

        # training the MODEL accroding to hyper parameters
        for param in hyper_params:
            print('----------------------------------------------------------------------')
            print(f'*                            {param["MODEL"]}                       *')
            print('----------------------------------------------------------------------')
            model = build_model(MODEL=param['MODEL'],
                                GraphLayers=param['GraphLayers'],
                                GraphNode=param['GraphNode'],
                                GraphActivation='relu',
                                GraphWeightInit='he_normal',
                                GraphWeightRegular=param['GraphWeightRegular'],
                                GraphDropout=param['GraphDropout'],
                                FCLayers=param['FCLayers'],
                                FCNode=param['FCNode'],
                                FCActivation='relu',
                                FCWeightInit='he_normal',
                                FCWeightRegular=param['FCWeightRegular'],
                                FCDropout=param['FCDropout'])
            model.summary()

            file = tempfile.NamedTemporaryFile()
            filename = file.name
            file.close()

            adam = optimizers.Adam(learning_rate=param['lr'])
            model.compile(optimizer=adam, loss='binary_crossentropy', metrics=['accuracy'])

            checkpoint = ModelCheckpoint(filepath=filename,
                                         monitor='val_loss', verbose=1, save_best_only=True)
            history=model.fit(x_data_train, y_train, batch_size=param['batch'], epochs=param['epoch'], validation_data=(x_data_val, y_val),
                              callbacks=[checkpoint], verbose=2)


            train_cost, val_cost = history.history['loss'], history.history['val_loss']
            train_acc, val_acc = history.history['accuracy'], history.history['val_accuracy']

            save_data(train_cost, f'../{IC50}nM_train_cost_{param["MODEL"]}.pkl')
            save_data(val_cost, f'../{IC50}nM_val_cost_{param["MODEL"]}.pkl')

            save_data(train_acc, f'../{IC50}nM_train_acc_{param["MODEL"]}.pkl')
            save_data(val_acc, f'../{IC50}nM_val_acc_{param["MODEL"]}.pkl')

            plot_cost(train_cost, val_cost, param['epoch'])
            plot_acc(train_acc, val_acc, param['epoch'])

            best_model = tf.keras.saving.load_model(filepath=filename)
            best_model.save(f'../{IC50}nM_best_model_{param["MODEL"]}.h5')
            shutil.rmtree(filename)

            best_model = tf.keras.saving.load_model(f'../{IC50}nM_best_model_{param["MODEL"]}.h5')
            y_pred_train = best_model.predict(x_data_train)
            y_pred_test = best_model.predict(x_data_test)

