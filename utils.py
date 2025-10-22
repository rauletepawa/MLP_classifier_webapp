import pandas as pd
import numpy as np
import pickle
import json


def find_repetition_indices(lst):
    repetition_indices = {}

    current_start = 0
    current_element = None

    for i, element in enumerate(lst):
        if element != current_element:
            if current_element is not None:
                current_end = i - 1
                repetition_indices[current_element] = (current_start, current_end)
            current_start = i
            current_element = element

    # Handle the last repetition if the list ends with a repeated element
    if current_element is not None:
        current_end = len(lst) - 1
        repetition_indices[current_element] = (current_start, current_end)

    return repetition_indices


def preprocess_and_vectorize(df, sp_index_dic):
    sp_list = list(df["Especie_id"])
    # print(f"Type of sp_index_dic keys: {type(list(sp_index_dic.keys())[0])}")
    # print(f"Type of df Especie_id: {type(df['Especie_id'].iloc[0])}")
    values_to_remove = []
    for sp in df["Especie_id"]:
        if sp not in sp_index_dic.keys():
            values_to_remove.append(sp)

    df_filtered = df[~df["Especie_id"].isin(values_to_remove)]
    # print(df_filtered)
    indices_dict = find_repetition_indices(list(df_filtered["Releve_ID"]))
    sp_real_length = len(list(sp_index_dic.values()))

    vector_dic = {}
    for key, value in indices_dict.items():
        my_vector = np.zeros(sp_real_length)
        tuple_ = indices_dict[key]
        sp_id_list = list(df_filtered["Especie_id"])[tuple_[0] : tuple_[1] + 1]

        indices_to_set = [sp_index_dic[i] for i in sp_id_list]
        values_to_set = list(df_filtered["Recubrimiento"])[tuple_[0] : tuple_[1] + 1]

        my_vector[indices_to_set] = values_to_set
        vector_dic[key] = my_vector

    return vector_dic, values_to_remove, indices_dict
