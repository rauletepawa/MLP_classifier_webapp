import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import io
import tensorflow as tf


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


def make_feature_dfs(mean_attr, feature_names):
    """Return importance_df, top_positive, top_negative as DataFrames."""
    importance_df = pd.DataFrame({
        "feature": list(feature_names),
        "attribution": mean_attr,
    })
    importance_df["abs_attr"] = importance_df["attribution"].abs()
    importance_df = importance_df.sort_values("abs_attr", ascending=False)

    top_positive = importance_df[importance_df["attribution"] > 0].sort_values(
        "attribution", ascending=False
    )
    top_negative = importance_df[importance_df["attribution"] < 0].sort_values(
        "attribution", ascending=True
    )

    return importance_df, top_positive, top_negative


def excel_bytes_for_class(importance_df, top_positive, top_negative, class_name):
    """Return bytes of an Excel file with three sheets for a class."""
    bio = io.BytesIO()
    # use openpyxl engine
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        importance_df.to_excel(
            writer, sheet_name="All_Features", float_format="%.10f", index=False
        )
        top_positive.to_excel(
            writer, sheet_name="Top_Positive", float_format="%.10f", index=False
        )
        top_negative.to_excel(
            writer, sheet_name="Top_Negative", float_format="%.10f", index=False
        )
    bio.seek(0)
    return bio.getvalue()


def plot_topn_png_bytes(importance_df, class_name, top_n=10):
    """Return PNG bytes for top_n features (positive and negative handled by sorting)."""
    # use top absolute values but show sign in labels
    df = (
        importance_df.copy().head(top_n).sort_values("attribution")
    )  # ascending so barh looks nice
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(df["feature"], df["attribution"])
    ax.set_title(f"Top {top_n} features for {class_name}")
    ax.set_xlabel("Attribution")
    plt.tight_layout()

    img_bytes = io.BytesIO()
    fig.savefig(img_bytes, format="png", dpi=200)
    plt.close(fig)
    img_bytes.seek(0)
    return img_bytes.getvalue()


def _as_tensor(x, dtype=tf.float32):
    """Ensure x is a tf.Tensor with proper dtype."""
    if isinstance(x, np.ndarray):
        return tf.convert_to_tensor(x, dtype=dtype)
    if isinstance(x, tf.Tensor):
        return tf.cast(x, dtype)
    # handle pandas Series / DataFrame rows
    try:
        import pandas as pd

        if isinstance(x, (pd.Series, pd.DataFrame)):
            return tf.convert_to_tensor(x.values, dtype=dtype)
    except Exception:
        pass
    return tf.convert_to_tensor(np.array(x), dtype=dtype)


def integrated_gradients(
    model, x_input, class_index, steps: int = 10, baseline=None, batch_size: int = 64
):
    """
    Compute Integrated Gradients for a single sample.

    Args:
      model: a Keras model that returns logits or probabilities with shape (batch, n_classes).
      x_input: single sample as shape (1, n_features) OR 1-D array of shape (n_features,).
      class_index: integer index of target class.
      steps: number of interpolation steps (default 50).
      baseline: baseline input (same shape as x_input). If None, uses zeros baseline.
      batch_size: used if interpolations are many; default 64 (not usually needed here).

    Returns:
      1-D numpy array of attributions (length = n_features).
    """
    # Convert input to tensor shape (1, n_features)
    x = _as_tensor(x_input)
    if len(x.shape) == 1:
        x = tf.expand_dims(x, axis=0)  # shape -> (1, n_features)
    x = tf.cast(x, tf.float32)

    # Baseline
    if baseline is None:
        baseline = tf.zeros_like(x)
    else:
        baseline = _as_tensor(baseline, dtype=tf.float32)
        if len(baseline.shape) == 1:
            baseline = tf.expand_dims(baseline, axis=0)

    # # of interpolation steps (exclude 0 so we don't duplicate baseline twice)
    # create alphas shape (steps,) from 0..1 inclusive
    alphas = tf.linspace(0.0, 1.0, steps)

    # Create interpolated inputs: shape (steps, n_features)
    # x_interp = baseline + alpha * (x - baseline)
    x_diff = x - baseline
    # expand x_diff and baseline to broadcast with alphas
    # baseline: (1, n_features) -> (steps, n_features) by broadcasting
    alphas_x = tf.reshape(alphas, (steps, 1))  # (steps,1)
    # interpolated = baseline + alpha * (x - baseline)
    interpolated = baseline + alphas_x * x_diff  # broadcasting -> (steps, n_features)

    # Compute gradients for all interpolated inputs in one gradient pass
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        # run the model on the whole batch of interpolated inputs
        preds = model(interpolated)  # shape (steps, n_classes)
        # if model returns more than 2 dims, adapt accordingly
        # pick the scalar output for class_index for each interpolation
        target_logits = preds[:, int(class_index)]

    grads = tape.gradient(target_logits, interpolated)  # shape (steps, n_features)

    # Some models might return None gradients for some shapes; guard:
    if grads is None:
        raise RuntimeError(
            "Gradient computation returned None. Ensure model's output is connected to input."
        )

    # Approximate integral: average gradients over alphas (trapezoidal could be used, but average is standard)
    avg_grads = tf.reduce_mean(grads, axis=0)  # shape (n_features,)

    # Integrated gradients: (x - baseline) * avg_grads
    integrated_grads = x_diff[0] * avg_grads  # both shape (n_features,)
    integrated_grads_np = integrated_grads.numpy().reshape(-1)  # 1-D numpy array

    return integrated_grads_np


def lookup_readable_name(label, thesaurus):
    """
    Try to map model label to a readable name using THESAURUS.
    Tries:
      - exact string match
      - int(label) -> string match (e.g. "0012" vs "12")
      - zero-pad to 4 digits ("12" -> "0012")
    Returns None if no mapping found.
    """

    if label is None:
        return None
    lab_str = str(label).strip()
    lab_upper = lab_str.upper()
    # exact
    if lab_str in thesaurus:
        return thesaurus[lab_str]
    if lab_upper in thesaurus:
        return thesaurus[lab_upper]
    # try stripping leading "L" (aliances codes often use L000)
    if lab_str.startswith("L") and lab_str[1:] in thesaurus:
        return thesaurus[lab_str[1:]]
    if lab_upper.startswith("L") and lab_upper[1:] in thesaurus:
        return thesaurus[lab_upper[1:]]
    # try plain int (if label like "0012" -> "12")
    try:
        lab_int = int(lab_str.lstrip("L").lstrip("l"))
        if str(lab_int) in thesaurus:
            return thesaurus[str(lab_int)]
        # try aliances-style code with L prefix and 3 digits
        l3 = f"L{str(lab_int).zfill(3)}"
        if l3 in thesaurus:
            return thesaurus[l3]
        # also allow 4 digits after L in case of extended codes
        l4 = f"L{str(lab_int).zfill(4)}"
        if l4 in thesaurus:
            return thesaurus[l4]
    except Exception:
        pass
    # try zero-pad 4
    try:
        z4 = lab_str.zfill(4)
        if z4 in thesaurus:
            return thesaurus[z4]
        # try aliances-style code with L prefix and 3 digits
        l3 = f"L{lab_str.zfill(3)}"
        if l3 in thesaurus:
            return thesaurus[l3]
        l4 = f"L{lab_str.zfill(4)}"
        if l4 in thesaurus:
            return thesaurus[l4]
    except Exception:
        pass
    return None
