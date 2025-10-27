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
from sklearn.metrics import mean_squared_error, mean_absolute_error,classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve, auc


def load_pickle(path_fname):
    with open(path_fname, 'rb') as fr:
        data_dict = pickle.load(fr)

    return data_dict

def split_train_test(dataset, train_index, test_index, val_index):

    train_set = [dataset[i] for i in train_index]
    test_set = [dataset[i] for i in test_index]
    val_set = [dataset[i] for i in val_index]

    train_set = np.array(train_set)
    test_set = np.array(test_set)
    val_set = np.array(val_set)

    return train_set, test_set, val_set

def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)

def precision(y_true, y_pred):
    return precision_score(y_true, y_pred)

def recall(y_true, y_pred):
    return recall_score(y_true, y_pred)

def f1(y_true, y_pred):
    return f1_score(y_true, y_pred)

def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)

def roc_auc(y_true, y_pred):
    return roc_auc_score(y_true, y_pred)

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

def plot_roc_curve(y_true, y_pred):
    fpr, tpr, _ = roc_curve(y_true, y_pred,pos_label=1)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = {:.2f})'.format(roc_auc))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    # plt.savefig(kwargs['path_fname_roc_curve'])
    plt.show()


IC50s = [1000]#, 1000]
MODELS=['GCN']#, 'GAT', 'GatedGCN']

for IC50 in IC50s:
    print('**********************************************************************')
    print(f'*                            {IC50}nM                               *')
    print('**********************************************************************')
    # Read the dataset
    path_EGFR = f'../EGFR_inhibit_{IC50}nM.csv'
    df = pd.read_csv(path_EGFR)

    # Setting to encode atomic/bond feature conditions
    atom_encoder = Featurizer([
        features.Symbol(),  # element
        features.Degree(),  # the number of direct bonds for each heavy atom
        features.TotalNumHs(),  # the number of Hs on each heavy atom
        features.Ring()  # Ring or not
    ])
    bond_encoder = Featurizer([
        features.BondType(),  # bond type
        features.Ring()  # Ring or not
    ])

    mol_encoder = MolecularGraphEncoder(atom_encoder=atom_encoder,
                                        bond_encoder=bond_encoder)

    # Make the input & output from DataFrame
    x, y = df['SMILES'].values, df[f'inhibit_{IC50}nM'].values
    y = tf.keras.utils.to_categorical(y, num_classes=2)

    train_index, test_index, val_index = load_pickle(f'../{IC50}nM_train_index.pkl'),\
                                         load_pickle(f'../{IC50}nM_test_index.pkl'),\
                                         load_pickle(f'../{IC50}nM_val_index.pkl')

    x_train, x_test, x_val = split_train_test(x, train_index, test_index, val_index)
    y_train, y_test, y_val = split_train_test(y, train_index, test_index, val_index)

    x_data_train, x_data_test, x_data_val = mol_encoder(x_train, processes=1), mol_encoder(x_test, processes=1), mol_encoder(x_val, processes=1)

    y_train_eval = np.argmax(y_train, axis=1)
    y_test_eval = np.argmax(y_test, axis=1)
    for MODEL in MODELS:
        print('----------------------------------------------------------------------')
        print(f'*                            {MODEL}                       *')
        print('----------------------------------------------------------------------')
        best_model = tf.keras.saving.load_model(f'../{IC50}nM_best_model_{MODEL}.h5')

        y_pred_train = best_model.predict(x_data_train)
        y_pred_train = np.argmax(y_pred_train, axis=1)
        y_pred_test = best_model.predict(x_data_test)
        y_pred_test = np.argmax(y_pred_test, axis=1)

        train_accuracy = accuracy(y_train_eval, y_pred_train)
        test_accuracy = accuracy(y_test_eval, y_pred_test)

        train_precision = precision(y_train_eval, y_pred_train)
        test_precision = precision(y_test_eval, y_pred_test)

        train_recall = recall(y_train_eval, y_pred_train)
        test_recall = recall(y_test_eval, y_pred_test)

        train_f1 = f1(y_train_eval, y_pred_train)
        test_f1 = f1(y_test_eval, y_pred_test)

        train_roc_auc = roc_auc(y_train_eval, y_pred_train)
        test_roc_auc = roc_auc(y_test_eval, y_pred_test)


        print('===================================================================================================')
        print('The performance of trained model for train set and test set')
        print('===================================================================================================')
        print('[train]')
        print(f'Accuracy: {train_accuracy:.2f} / Precision: {train_precision:.2f} / Recall: {train_recall:.2f} / F1 Score: {train_f1:.2f} / ROC AUC: {train_roc_auc:.2f}')
        print('[test]')
        print(f'Accuracy: {test_accuracy:.2f} / Precision: {test_precision:.2f} / Recall: {test_recall:.2f} / F1 Score: {test_f1:.2f} / ROC AUC: {test_roc_auc:.2f}')

        plot_roc_curve(y_train_eval, y_pred_train)
        plot_roc_curve(y_test_eval, y_pred_test)

        # train_cost = load_pickle(f'../{IC}')
        gam_model= GradientActivationMapping(best_model,[f'{MODEL}_1', f'{MODEL}_2', f'{MODEL}_3'],
                                             discard_negative_values=False, output_activation=None)
        gam_train = gam_model(x_data_train.separate())
        gam_test = gam_model(x_data_test.separate())
        from molgraph.chemistry import vis
        vis.visualize_maps(molecule=x_test[0], maps=gam_test[0],save_path='../GAM.png')
        # plt.show()