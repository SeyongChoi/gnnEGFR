import scipy
import pickle
import numpy as np
import pandas as pd
from rdkit import Chem


class Engineering():
    def __init__(self, path_fname):

        self.df_dataset = pd.read_csv(path_fname)

    def sort_dataset(self, dataframe, sort_cols, drop=False):
        '''
        기준 column 을 입력해 dataframe 의 정렬을 진행
        '''
        # ** 입력한 column 을따라 정렬 진행 후 index 초기화(drop=True) ** #
        dataframe = dataframe.sort_values(sort_cols).reset_index(drop=drop)

        return dataframe

    def filter_dataset(self, dataframe, filter_key_values, filter_cols=None):
        '''
        입력 받은 dataframe 에 대해 특정 column 값을 가지는 새로운 dataframe 으로 필터링 진행
        '''
        # ** 입력한 column 조건(KEY)에 대해 필요한 값(VALUE)에 대한 필터링 진행 ** #
        for key, value in filter_key_values.items():
            dataframe = dataframe[dataframe[key] == value]

        # ** 필요한 column 만 가질수 있도록 필터링 진행 ** #
        if filter_cols != None:
            dataframe = dataframe[filter_cols]

        return dataframe

    def extract_issue_mol(self, dataframe, IC50):
        '''
        중복된 물질에 대해 서로 다른 asssay로 얻어낸 activity결과를 필요 IC50 값에 따라서 통일되지 않은 물질의 id 및 index 추출
        '''

        # ** cid 의 고유값 추출 ** #
        cid_uniq = np.unique(dataframe['cid'])

        # ** 문제가 되는 cid 및 index 저장 리스트 ** #
        issue_cids = []
        issue_cids_index = []

        # ** cid 고유 값에 대한 loop 를 진행해 문제 cid 추출 진행 ** #
        for cid in cid_uniq:
            dataframe_temp = dataframe[dataframe['cid'] == cid]
            index_temp = dataframe[dataframe['cid'] == cid].index.tolist()

            # ** 필요 IC50의 중복 물질의 assay 결과가 통일 되어 있는지 아닌지 판별 ** #
            if not (all(dataframe_temp[f'inhibit_{IC50}nM'] != 1) or all(dataframe_temp[f'inhibit_{IC50}nM'] != 0)):
                issue_cids.append(cid)
                issue_cids_index += index_temp

        return issue_cids, issue_cids_index

    def feature_eng_(self, filter_key_values, sort_cols, filter_cols=None, sort_drop=False, filter=False, sort=True):
        '''
        dataset 에 대해 filtering 과 sorting 진행
        '''
        if filter:
            df_dataset = self.filter_dataset(self.df_dataset, filter_key_values, filter_cols=filter_cols)

        if sort:
            df_dataset = self.sort_dataset(self.df_dataset, sort_cols, drop=sort_drop)

        return df_dataset

    def extract_new_dataframe(self, IC50, filter_key_values, sort_cols, filter_cols, sort_drop, filter, sort):

        df_dataset = self.feature_eng_(filter_key_values, sort_cols,
                                       filter_cols = filter_cols,
                                       sort_drop=sort_drop,
                                       filter=filter, sort = sort)

        issue_cids, issue_cids_index = self.extract_issue_mol(df_dataset, IC50)

        new_df_dataset = df_dataset[['cid', 'cmpdname', 'SMILES', f'inhibit_{IC50}nM']]
        new_df_dataset = new_df_dataset.drop(issue_cids_index)
        new_df_dataset = new_df_dataset.drop_duplicates('cid').reset_index(drop=True)

        num_of_inhibit = len(new_df_dataset[new_df_dataset[f'inhibit_{IC50}nM'] == 1])
        num_of_uninhibit = len(new_df_dataset[new_df_dataset[f'inhibit_{IC50}nM'] == 0])

        print(f"Origin # of cid : {len(np.unique(self.df_dataset['cid']))}")
        print(f"[{IC50}nM]\n# of issue cid : {len(issue_cids)} --> {IC50}nM dataset # of cid : {len(np.unique(self.df_dataset['cid'])) - len(issue_cids)}")
        print(f'# of inhibit : {num_of_inhibit} / # of uninhibit : {num_of_uninhibit}')

        return new_df_dataset

def element2number(element):
    """
    Convert the string of element to number
    :param element: elementy symbol of atoms
    :return: the number of atom
    """
    if element == 'H':
        atom_number = 1
    elif element == 'He':
        atom_number = 2
    elif element == 'Li':
        atom_number = 3
    elif element == 'Be':
        atom_number = 4
    elif element == 'B':
        atom_number = 5
    elif element == 'C':
        atom_number = 6
    elif element == 'N':
        atom_number = 7
    elif element == 'O':
        atom_number = 8
    elif element == 'F':
        atom_number = 9
    elif element == 'Ne':
        atom_number = 10
    elif element == 'Na':
        atom_number = 11
    elif element == 'Mg':
        atom_number = 12
    elif element == 'Al':
        atom_number = 13
    elif element == 'Si':
        atom_number = 14
    elif element == 'P':
        atom_number = 15
    elif element == 'S':
        atom_number = 16
    elif element == 'Cl':
        atom_number = 17
    elif element == 'Ar':
        atom_number = 18
    elif element == 'K':
        atom_number = 19
    elif element == 'Ca':
        atom_number = 20
    elif element == 'Sc':
        atom_number = 21
    elif element == 'Ti':
        atom_number = 22
    elif element == 'V':
        atom_number = 23
    elif element == 'Cr':
        atom_number = 24
    elif element == 'Mn':
        atom_number = 25
    elif element == 'Fe':
        atom_number = 26
    elif element == 'Co':
        atom_number = 27
    elif element == 'Ni':
        atom_number = 28
    elif element == 'Cu':
        atom_number = 29
    elif element == 'Zn':
        atom_number = 30
    elif element == 'Ga':
        atom_number = 31
    elif element == 'Ge':
        atom_number = 32
    elif element == 'As':
        atom_number = 33
    elif element == 'Se':
        atom_number = 34
    elif element == 'Br':
        atom_number = 35
    elif element == 'Kr':
        atom_number = 36
    elif element == 'Rb':
        atom_number = 37
    elif element == 'Sr':
        atom_number = 38
    elif element == 'Y':
        atom_number = 39
    elif element == 'Zr':
        atom_number = 40
    elif element == 'Nb':
        atom_number = 41
    elif element == 'Mo':
        atom_number = 42
    elif element == 'Tc':
        atom_number = 43
    elif element == 'Ru':
        atom_number = 44
    elif element == 'Rh':
        atom_number = 45
    elif element == 'Pd':
        atom_number = 46
    elif element == 'Ag':
        atom_number = 47
    elif element == 'Cd':
        atom_number = 48
    elif element == 'In':
        atom_number = 49
    elif element == 'Sn':
        atom_number = 50
    elif element == 'Sb':
        atom_number = 51
    elif element == 'Te':
        atom_number = 52
    elif element == 'I':
        atom_number = 53
    elif element == 'Xe':
        atom_number = 54
    elif element == 'Cs':
        atom_number = 55
    elif element == 'Ba':
        atom_number = 56
    elif element == 'La':
        atom_number = 57
    elif element == 'Ce':
        atom_number = 58
    elif element == 'Pr':
        atom_number = 59
    elif element == 'Nd':
        atom_number = 60
    elif element == 'Pm':
        atom_number = 61
    elif element == 'Sm':
        atom_number = 62
    elif element == 'Eu':
        atom_number = 63
    elif element == 'Gd':
        atom_number = 64
    elif element == 'Tb':
        atom_number = 65
    elif element == 'Dy':
        atom_number = 66
    elif element == 'Ho':
        atom_number = 67
    elif element == 'Er':
        atom_number = 68
    elif element == 'Tm':
        atom_number = 69
    elif element == 'Yb':
        atom_number = 70
    elif element == 'Lu':
        atom_number = 71
    elif element == 'Hf':
        atom_number = 72
    elif element == 'Ta':
        atom_number = 73
    elif element == 'W':
        atom_number = 74
    elif element == 'Re':
        atom_number = 75
    elif element == 'Os':
        atom_number = 76
    elif element == 'Ir':
        atom_number = 77
    elif element == 'Pt':
        atom_number = 78
    elif element == 'Au':
        atom_number = 79
    elif element == 'Hg':
        atom_number = 80
    elif element == 'Tl':
        atom_number = 81
    elif element == 'Pb':
        atom_number = 82
    elif element == 'Bi':
        atom_number = 83
    elif element == 'Po':
        atom_number = 84
    elif element == 'At':
        atom_number = 85
    elif element == 'Rn':
        atom_number = 86
    elif element == 'Fr':
        atom_number = 87
    elif element == 'Ra':
        atom_number = 88
    elif element == 'Ac':
        atom_number = 89
    elif element == 'Th':
        atom_number = 90
    elif element == 'Pa':
        atom_number = 91
    elif element == 'U':
        atom_number = 92
    elif element == 'Np':
        atom_number = 93
    elif element == 'Pu':
        atom_number = 94
    elif element == 'Am':
        atom_number = 95
    elif element == 'Cm':
        atom_number = 96
    elif element == 'Bk':
        atom_number = 97
    elif element == 'Cf':
        atom_number = 98
    elif element == 'Es':
        atom_number = 99
    elif element == 'Fm':
        atom_number = 100
    elif element == 'Md':
        atom_number = 101
    elif element == 'No':
        atom_number = 102
    elif element == 'Lr':
        atom_number = 103
    elif element == 'Rf':
        atom_number = 104
    elif element == 'Db':
        atom_number = 105
    elif element == 'Sg':
        atom_number = 106
    elif element == 'Bh':
        atom_number = 107
    elif element == 'Hs':
        atom_number = 108
    elif element == 'Mt':
        atom_number = 109
    elif element == 'Ds':
        atom_number = 110
    elif element == 'Rg':
        atom_number = 111
    elif element == 'Cn':
        atom_number = 112
    elif element == 'Nh':
        atom_number = 113
    elif element == 'Fl':
        atom_number = 114
    elif element == 'Mc':
        atom_number = 115
    elif element == 'Lv':
        atom_number = 116
    elif element == 'Ts':
        atom_number = 117
    elif element == 'Og':
        atom_number = 118

    return atom_number

class MolFromSmile():
    def __init__(self, mol_smiles):

        # a smile of molecule, which is an input.
        self.smiles = mol_smiles

        # 'mol' object declared by 'Chem' in 'RDkit package'
        self.mol = Chem.MolFromSmiles(self.smiles)

        # count the number of atoms excluding H atoms in a molecule
        self.num_atom = int(self.mol.GetNumAtoms())

    def count_atom(self):
        """
        Count the number of heavy atoms in a molecule(w/o Hs)
        """
        return self.num_atom

    def get_element(self):
        """
        Collect the element information of each heavy atom in a molecule(w/o Hs) --> Feature 1
        """
        # in Symbol
        elements_symbol = [atoms.GetSymbol() for atoms in self.mol.GetAtoms()]

        # Symbols convert to Atom Number
        elements_number = [element2number(element) for element in elements_symbol]

        return np.array(elements_number).reshape(-1, 1)

    def get_num_bonds(self):
        """
        Get the number of direct bonds for each heavy atom in a molecule(w/o Hs) --> Feature 2
        """
        bonds = [atoms.GetDegree() for atoms in self.mol.GetAtoms()]

        return np.array(bonds).reshape(-1,1)

    def get_num_Hs(self):
        """
        Get the number of Hs on each heavy atom in a molecule --> Featrue 3
        """
        num_Hs = [atoms.GetTotalNumHs() for atoms in self.mol.GetAtoms()]
        return np.array(num_Hs).reshape(-1,1)

    def is_in_ring(self):
        """
        Is a heavy atom in Ring?(w/o Hs) --> Feature 4
        """
        rings = [atoms.IsInRing() for atoms in self.mol.GetAtoms()]

        return np.array(rings).reshape(-1, 1)

    def get_identity(self):
        """
        Get the identity matrix for a molecule(w/o Hs, only heavy atom)
        """
        I = np.zeros((self.num_atom, self.num_atom))
        for i in range(self.num_atom):
            I[i,i] = 1
        return I

    def get_adj(self):
        """
        Get the Adjacency Matrix for a molecule(w/o Hs, only heavy atom)
        """
        A = Chem.rdmolops.GetAdjacencyMatrix(self.mol)
        return A

    def get_norm_adj(self):
        """
        Get the normalize Adjacency Matrix for a molecule(w/o Hs, only heavy atom) to use GCN(Graph Convolutional Network)
        [ref) T.N. Kipf. arXiv preprint arXiv:1609.02907 (2016)]
        """
        Adj = self.get_adj()
        Iden = self.get_identity()
        hat_degree = np.zeros((self.num_atom, self.num_atom))

        hat_adj_matrix = Adj + Iden
        # get the hat degree matrix
        for i in range(self.num_atom):
            hat_degree[i, i] = np.sum(hat_adj_matrix[i,:])

        hat_degree_pwr = scipy.linalg.fractional_matrix_power(hat_degree, -1/2)

        norm_adj = np.matmul(hat_degree_pwr, hat_adj_matrix)
        norm_adj = np.matmul(norm_adj, hat_degree_pwr)

        return norm_adj

class Encoding():
    def __init__(self, dataframe, IC50):
        self.dataframe = dataframe
        self.num_mol = self.dataframe.shape[0]

        self.smiles_set = [self.dataframe.iloc[i]['SMILES'] for i in range(self.num_mol)]
        self.inhibit_set = [self.dataframe.iloc[i][f'inhibit_{IC50}nM'] for i in range(self.num_mol)]

        self.num_atom_set = [MolFromSmile(self.smiles_set[i]).num_atom for i in range(self.num_mol)]
        self.max_num_atom = max(self.num_atom_set)

    def unique_value(self, feature_list):
        """
        Find the unique vlaue for each list of feature
        """
        return np.unique(np.concatenate(feature_list))

    def one_hot_encoding(self, x, unique_list):
        """
        Do one hot encoding for each feature list of each atom in a molecule
        x : temporary feature value
        unique_list : the unique value list for a feature same with 'x' feature
        """
        return np.squeeze(np.array(list(map(lambda s: x == s, unique_list)), dtype=np.int64), axis=2).T

    def extract_features(self):
        """
        Extract the list of atomic features for all of the molecules in dataset
        Features : atomic number / existing in ring / # of direct neighbor heavy atoms / # of attached Hs
        """

        atom_number_set = [MolFromSmile(self.smiles_set[i]).get_element() for i in range(self.num_mol)]
        num_bond_set = [MolFromSmile(self.smiles_set[i]).get_num_bonds() for i in range(self.num_mol)]
        num_Hs_set = [MolFromSmile(self.smiles_set[i]).get_num_Hs() for i in range(self.num_mol)]
        ring_set = [MolFromSmile(self.smiles_set[i]).is_in_ring() for i in range(self.num_mol)]

        return atom_number_set, num_bond_set, num_Hs_set, ring_set

    def uniq_features(self):
        """
        Extract the unique value of each atomic features where in all the molecules
        """
        atom_number_set, num_bond_set, num_Hs_set, ring_set = self.extract_features()

        atom_number_uniq = self.unique_value(atom_number_set)
        num_bond_uniq = self.unique_value(num_bond_set)
        num_Hs_uniq = self.unique_value(num_Hs_set)
        ring_uniq = self.unique_value(ring_set)

        return atom_number_uniq, num_bond_uniq, num_Hs_uniq, ring_uniq

    def make_feature_matrix(self):
        """
        Make the Feature matrix wtih feature lists
        col: 0 = atom number / 1 = # of direct bond (degree) / 2 = # of attached Hs / 3 = whether atom in ring or not
        """
        atom_number_set, num_bond_set, num_Hs_set, ring_set = self.extract_features()
        feature_matrix_list = []
        for i in range(self.num_mol):
            feature_matrix_temp = np.zeros((self.max_num_atom, 4))

            atom_number_temp = atom_number_set[i]
            num_bond_temp = num_bond_set[i]
            num_Hs_temp = num_Hs_set[i]
            ring_temp = ring_set[i]

            num_atom_temp = atom_number_temp.shape[0]

            feature_matrix_temp[:num_atom_temp, 0] = atom_number_temp[:, 0]
            feature_matrix_temp[:num_atom_temp, 1] = num_bond_temp[:, 0]
            feature_matrix_temp[:num_atom_temp, 2] = num_Hs_temp[:, 0]
            feature_matrix_temp[:num_atom_temp, 3] = ring_temp[:, 0]

            feature_matrix_list.append(feature_matrix_temp)

        return np.array(feature_matrix_list).reshape(self.num_mol, self.max_num_atom, 4)

    def make_feature_matrix_one_hot(self):
        """
        Make the Feature matrix wtih feature lists by using one hot encoding
        """
        atom_number_uniq, num_bond_uniq, num_Hs_uniq, ring_uniq = self.uniq_features()
        atom_number_set, num_bond_set, num_Hs_set, ring_set = self.extract_features()

        feature_matrix_list = []
        for i in range(self.num_mol):
            feature_matrix_temp = np.zeros(
                (self.max_num_atom, len(atom_number_uniq) + len(num_bond_uniq) + len(num_Hs_uniq) + len(ring_uniq)))

            atom_number_temp = atom_number_set[i]
            num_bond_temp = num_bond_set[i]
            num_Hs_temp = num_Hs_set[i]
            ring_temp = ring_set[i]

            num_atom_temp = atom_number_temp.shape[0]

            feature_matrix_temp[:num_atom_temp, 0:len(atom_number_uniq)] = self.one_hot_encoding(atom_number_temp,
                                                                                                 atom_number_uniq)[:, :]
            feature_matrix_temp[:num_atom_temp,
            len(atom_number_uniq):len(atom_number_uniq) + len(num_bond_uniq)] = self.one_hot_encoding(num_bond_temp,
                                                                                                      num_bond_uniq)[:,
                                                                                :]
            feature_matrix_temp[:num_atom_temp,
            len(atom_number_uniq) + len(num_bond_uniq):len(atom_number_uniq) + len(num_bond_uniq) + len(
                num_Hs_uniq)] = self.one_hot_encoding(num_Hs_temp, num_Hs_uniq)[:, :]
            feature_matrix_temp[:num_atom_temp,
            len(atom_number_uniq) + len(num_bond_uniq) + len(num_Hs_uniq):] = self.one_hot_encoding(ring_temp,
                                                                                                    ring_uniq)[:, :]

            feature_matrix_list.append(feature_matrix_temp)

        return np.array(feature_matrix_list).reshape(self.num_mol, self.max_num_atom,
                                                     len(atom_number_uniq) + len(num_bond_uniq) + len(
                                                         num_Hs_uniq) + len(ring_uniq))

    def make_adj_matrix(self):
        """
        Make the Adjacency Matrix list for all the molecules
        """
        adj_matrix_list = []
        for i in range(self.num_mol):
            adj_matrix_set = np.zeros((self.max_num_atom, self.max_num_atom))
            adj_matrix_temp = MolFromSmile(self.smiles_set[i]).get_adj()
            adj_matrix_set[:adj_matrix_temp.shape[0], :adj_matrix_temp.shape[1]] = adj_matrix_temp[:, :]

            adj_matrix_list.append(adj_matrix_set)

        return np.array(adj_matrix_list).reshape(self.num_mol, self.max_num_atom, self.max_num_atom)

    def make_norm_adj_matrix(self):
        """
        Make the normalized Adjacency Matrix list for all the molecules to use GCN
        """
        adj_matrix_list = []
        for i in range(self.num_mol):
            adj_matrix_set = np.zeros((self.max_num_atom, self.max_num_atom))
            adj_matrix_temp = MolFromSmile(self.smiles_set[i]).get_norm_adj()
            adj_matrix_set[:adj_matrix_temp.shape[0], :adj_matrix_temp.shape[1]] = adj_matrix_temp[:, :]

            adj_matrix_list.append(adj_matrix_set)

        return np.array(adj_matrix_list).reshape(self.num_mol, self.max_num_atom, self.max_num_atom)

class Pre_process(Encoding):
    def min_max_norm(self, feature_array):
        """
        Normalize the list by using min-max normalization
        """
        norm_feature = (feature_array - feature_array.min()) / (feature_array.max() - feature_array.min())

        return norm_feature

    def save_data(self, dataset, path_save_dir):
        """
        Save the dataset as .pkl format
        """
        with open(path_save_dir, 'wb') as fw:
            pickle.dump(dataset, fw)

        return

    def get_matrix(self, norm=True):
        """
        Get the feature matrix and the adjacency matrix
        """
        feature_matrix_set = self.make_feature_matrix()
        feature_matrix_one_hot_set = self.make_feature_matrix_one_hot()
        adj_matrix_set = self.make_adj_matrix()
        norm_adj_matrix_set = self.make_norm_adj_matrix()

        # normalization --> atom number, # of bond(=neighbor atoms), # of attached Hs
        if norm == True:
            feature_matrix_set[:, :, 0] = self.min_max_norm(feature_matrix_set[:, :, 0])  # atom number
            feature_matrix_set[:, :, 1] = self.min_max_norm(feature_matrix_set[:, :, 1])  # the number of bonds
            feature_matrix_set[:, :, 2] = self.min_max_norm(feature_matrix_set[:, :, 2])  # the number of Hs

        return feature_matrix_set, feature_matrix_one_hot_set, adj_matrix_set, norm_adj_matrix_set

    def random_train_test_index(self, train_ratio=0.7, test_ratio=0.3, num_fold=None, k_fold=False):
        """
        Get the train, test, validation set index from the dataset randomly(whatever k-fold used or not)
        """
        # no K-fold cross validation split
        if k_fold == False:
            print('Get the train, test, val dataset index(w/o K-fold)[train_ratio = {}, test_ratio = {}]'.format(
                train_ratio, test_ratio))
            num_dataset = self.num_mol
            num_train_set = int(num_dataset * train_ratio * 0.9)
            num_test_set = int(num_dataset * test_ratio)

            index_list = [i for i in range(num_dataset)]
            random.shuffle(index_list)

            train_index = index_list[:num_train_set]
            test_index = index_list[num_train_set:(num_train_set + num_test_set)]
            val_index = index_list[num_train_set + num_test_set:]

            return train_index, test_index, val_index

        # K-fold cross validation split
        else:
            if num_fold is None:
                raise ValueError(
                    "There is not the number of folding for dataset in 'num_fold' variable, num_fold={}".format(
                        num_fold))

            else:
                num_dataset = self.num_mol
                test_ratio = 1 / num_fold
                train_ratio = 1 - (test_ratio)
                print('Get the train, test, val dataset index(w/ K-fold)[train_ratio = {}, test_ratio = {}]'.format(
                    train_ratio, test_ratio))
                num_train_set = int(num_dataset * train_ratio)
                num_test_set = int(num_dataset * test_ratio)

                train_index_dict = dict()
                test_index_dict = dict()
                val_index_dict = dict()

                index_list = [i for i in range(num_dataset)]
                random.shuffle(index_list)

                for k in range(num_fold):
                    index_list_copy = copy.deepcopy(index_list)
                    test_index_dict['{}_fold'.format(k + 1)] = index_list_copy[k * num_test_set: (k + 1) * num_test_set]

                    for i in range(num_test_set):
                        test_index_list_temp = test_index_dict['{}_fold'.format(k + 1)]
                        index_list_copy.remove(test_index_list_temp[i])

                    random.shuffle(index_list_copy)

                    train_index_dict['{}_fold'.format(k + 1)] = index_list_copy[:int(num_train_set * 0.9)]
                    val_index_dict['{}_fold'.format(k + 1)] = index_list_copy[
                                                              int(num_train_set * 0.9):]  # validation set is 10% dataset from train dataset

                for k_forward in range(num_fold):
                    for k_backward in range(num_fold - k_forward):
                        check = test_index_dict['{}_fold'.format(k_forward + 1)] not in test_index_dict[
                            '{}_fold'.format(k_backward + 1)]
                        if check == False:
                            ValueError('There is error in k-fold index split')

                return train_index_dict, test_index_dict, val_index_dict

    def split_train_test(self, dataset, train_index, test_index, val_index):
        """
        Split the dataset as train, test, and validation by using each of index.
        """
        if len(dataset.shape) == 2:

            train_set = [dataset[train_index[i]] for i in range(len(train_index))]
            test_set = [dataset[test_index[i]] for i in range(len(test_index))]
            val_set = [dataset[val_index[i]] for i in range(len(val_index))]

            train_set = np.array(train_set).reshape(-1, dataset.shape[1])
            test_set = np.array(test_set).reshape(-1, dataset.shape[1])
            val_set = np.array(val_set).reshape(-1, dataset.shape[1])

        else:
            train_set = np.zeros((len(train_index), dataset.shape[1], dataset.shape[2]))
            test_set = np.zeros((len(test_index), dataset.shape[1], dataset.shape[2]))
            val_set = np.zeros((len(val_index), dataset.shape[1], dataset.shape[2]))

            for i in range(len(train_index)):
                train_set[i, :, :] = dataset[train_index[i], :, :]

            for j in range(len(test_index)):
                test_set[j, :, :] = dataset[test_index[j], :, :]

            for k in range(len(val_index)):
                val_set[k, :, :] = dataset[val_index[k], :, :]

        return train_set, test_set, val_set

    def split_matrix(self, train_ratio=0.7, test_ratio=0.3, num_fold=None, path_save_dir=None, k_fold=False):
        """
        Split the feature matrix set, adjacency matrix, and inhibit set as train, test, and validation set
        """
        feature_matrix_set, feature_matrix_one_hot_set, adj_matrix_set, norm_adj_matrix_set = self.get_matrix()
        inhibit_set = np.array(self.inhibit_set).reshape(-1, 1)

        if k_fold == False:
            train_index, test_index, val_index = self.random_train_test_index(train_ratio, test_ratio)

            train_feature_set, test_feature_set, val_feature_set = self.split_train_test(feature_matrix_set,
                                                                                         train_index,
                                                                                         test_index,
                                                                                         val_index)

            train_feature_one_hot_set, test_feature_one_hot_set, val_feature_one_hot_set = self.split_train_test(
                feature_matrix_one_hot_set,
                train_index,
                test_index,
                val_index)
            train_adj_set, test_adj_set, val_adj_set = self.split_train_test(adj_matrix_set,
                                                                             train_index,
                                                                             test_index,
                                                                             val_index)

            train_norm_adj_set, test_norm_adj_set, val_norm_adj_set = self.split_train_test(norm_adj_matrix_set,
                                                                                            train_index,
                                                                                            test_index,
                                                                                            val_index)

            train_inhibit_set, test_inhibit_set, val_inhibit_set = self.split_train_test(inhibit_set,
                                                                                         train_index,
                                                                                         test_index,
                                                                                         val_index)

            train_dataset = [train_feature_set, train_feature_one_hot_set, train_adj_set, train_norm_adj_set,
                             train_inhibit_set]
            test_dataset = [test_feature_set, test_feature_one_hot_set, test_adj_set, test_norm_adj_set,
                            test_inhibit_set]
            val_dataset = [val_feature_set, val_feature_one_hot_set, val_adj_set, val_norm_adj_set, val_inhibit_set]

            if path_save_dir is not None:
                self.save_data(train_dataset, path_save_dir + 'train_dataset_wo_k_fold.pkl')
                self.save_data(test_dataset, path_save_dir + 'test_dataset_wo_k_fold.pkl')
                self.save_data(val_dataset, path_save_dir + 'val_dataset_wo_k_fold.pkl')

            return train_dataset, test_dataset, val_dataset

        else:

            train_index_dict, test_index_dict, val_index_dict = self.random_train_test_index(num_fold=num_fold,
                                                                                             k_fold=k_fold)
            train_dataset_dict, test_dataset_dict, val_dataset_dict = dict(), dict(), dict()

            for k in range(num_fold):
                train_index = train_index_dict['{}_fold'.format(k + 1)]
                test_index = test_index_dict['{}_fold'.format(k + 1)]
                val_index = val_index_dict['{}_fold'.format(k + 1)]

                train_feature_set, test_feature_set, val_feature_set = self.split_train_test(feature_matrix_set,
                                                                                             train_index,
                                                                                             test_index,
                                                                                             val_index)

                train_feature_one_hot_set, test_feature_one_hot_set, val_feature_one_hot_set = self.split_train_test(
                    feature_matrix_one_hot_set,
                    train_index,
                    test_index,
                    val_index)
                train_adj_set, test_adj_set, val_adj_set = self.split_train_test(adj_matrix_set,
                                                                                 train_index,
                                                                                 test_index,
                                                                                 val_index)

                train_norm_adj_set, test_norm_adj_set, val_norm_adj_set = self.split_train_test(norm_adj_matrix_set,
                                                                                                train_index,
                                                                                                test_index,
                                                                                                val_index)

                train_inhibit_set, test_inhibit_set, val_inhibit_set = self.split_train_test(inhibit_set,
                                                                                             train_index,
                                                                                             test_index,
                                                                                             val_index)

                train_dataset = [train_feature_set, train_feature_one_hot_set, train_adj_set, train_norm_adj_set,
                                 train_inhibit_set]
                test_dataset = [test_feature_set, test_feature_one_hot_set, test_adj_set, test_norm_adj_set,
                                test_inhibit_set]
                val_dataset = [val_feature_set, val_feature_one_hot_set, val_adj_set, val_norm_adj_set, val_inhibit_set]

                train_dataset_dict['{}_fold'.format(k + 1)] = train_dataset
                test_dataset_dict['{}_fold'.format(k + 1)] = test_dataset
                val_dataset_dict['{}_fold'.format(k + 1)] = val_dataset

            if path_save_dir is not None:
                self.save_data(train_dataset_dict, path_save_dir + 'train_dataset_dict_w_k_fold.pkl')
                self.save_data(test_dataset_dict, path_save_dir + 'test_dataset_dict_w_k_fold.pkl')
                self.save_data(val_dataset_dict, path_save_dir + 'val_dataset_dict_w_k_fold.pkl')

            return train_dataset_dict, test_dataset_dict, val_dataset_dict

if __name__ == '__main__':
    path_fname = '../GeneID_1956_bioactivity_gene_add_SMILES.csv'
    IC50 = 1000

    filter_key_values = {'activity': 'Active',
                         'protacxn': 'P00533',
                         'acname': 'IC50',
                         'aidsrcname': 'ChEMBL',
                         'acqualifier': '='}
    filter_cols = ['cid', 'cmpdname', 'acvalue']

    sort_cols = ['cid']
    sort_drop = True

    filter = False
    sort = True

    df_1000 = Engineering(path_fname).extract_new_dataframe(IC50, filter_key_values, sort_cols, filter_cols, sort_drop, filter, sort)
