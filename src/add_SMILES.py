import warnings
import numpy as np
import pandas as pd
from pubchempy import Compound

warnings.filterwarnings('ignore')
class Preprocess():
    def __init__(self, path_fname):

        self.df_dataset = pd.read_csv(path_fname)

    def sort_dataset(self, dataframe, sort_cols, drop=False):

        # ** 입력한 column 을 기준으로 정렬 진행 후 index 초기화(drop=True) ** #
        dataframe = dataframe.sort_values(sort_cols).reset_index(drop=drop)

        return dataframe

    def filter_dataset(self, dataframe, filter_key_values, filter_cols=None):

        # ** 입력한 column 조건(KEY)에 대해 필요한 값(VALUE)에 대한 필터링 진행 ** #
        for key, value in filter_key_values.items():
            dataframe = dataframe[dataframe[key] == value]

        # ** 필요한 column 만 가질수 있도록 필터링 진행 ** #
        if filter_cols != None:
            dataframe = dataframe[filter_cols]

        return dataframe

    def feature_eng_(self, filter_key_values, sort_cols, filter_cols=None, sort_drop=False):

        df_dataset = self.filter_dataset(self.df_dataset, filter_key_values, filter_cols=filter_cols)
        df_dataset = self.sort_dataset(df_dataset, sort_cols, drop=sort_drop)

        df_dataset['SMILES'] = ''
        df_dataset['acvalue[nM]'] = 1000 * df_dataset['acvalue']
        df_dataset['inhibit_1000nM'] = 1
        df_dataset['inhibit_100nM'] = 1
        df_dataset['inhibit_10nM'] = 1

        for i in range(df_dataset.shape[0]):
            if (i % 100)==0:
                print(f'{i}')
            df_dataset['SMILES'][i] = Compound.from_cid(str(df_dataset['cid'][i])).isomeric_smiles

            if df_dataset['acvalue[nM]'][i] > 1000:
                df_dataset['inhibit_1000nM'][i] = 0

            if df_dataset['acvalue[nM]'][i] > 100:
                df_dataset['inhibit_100nM'][i] = 0

            if df_dataset['acvalue[nM]'][i] > 10:
                df_dataset['inhibit_10nM'][i] = 0

        return df_dataset

path_fname = '../GeneID_1956_bioactivity_gene.csv'
filter_key_values = {'activity':'Active',
                     'protacxn':'P00533',
                     'acname':'IC50',
                     'aidsrcname':'ChEMBL',
                     'acqualifier':'='}
filter_cols = ['cid', 'cmpdname', 'acvalue']
sort_cols = ['cid']
sort_drop = True

df_EGFR = Preprocess(path_fname).feature_eng_(filter_key_values, sort_cols, filter_cols=filter_cols, sort_drop = sort_drop)
df_EGFR.to_csv('../GeneID_1956_bioactivity_gene_add_SMILES.csv', index=False)