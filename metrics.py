import numpy as np
from sklearn import metrics
from scipy.optimize import linear_sum_assignment


def computeIndex(a_label, b_label):
    ri = metrics.rand_score(a_label, b_label)
    nmi = metrics.normalized_mutual_info_score(a_label, b_label)
    return ri, nmi


def generate_confusion_matrix(gt_labels, pred_labels):
    unique_gt_labels = sorted(set(gt_labels))
    unique_pred_labels = sorted(set(pred_labels))
    matrix = np.zeros((len(unique_gt_labels), len(unique_pred_labels)),
                      dtype=int)
    for gt, pred in zip(gt_labels, pred_labels):
        row_idx = unique_gt_labels.index(gt)
        col_idx = unique_pred_labels.index(pred)
        matrix[row_idx, col_idx] += 1

    return unique_gt_labels, unique_pred_labels, matrix

def calculate_AP_AR_AF1(gt_labels, pred_labels):
    P_list, R_list, F1_list, weights = [], [], [], []
    unique_gt, unique_pred, confusion_matrix = generate_confusion_matrix(
        gt_labels, pred_labels)
    row_ind, col_ind = linear_sum_assignment(confusion_matrix, True)
    match_number = len(row_ind)
    for i in range(match_number):
        equal_indices = np.where(gt_labels == unique_gt[row_ind[i]])[0]
        cluster_values = pred_labels[equal_indices]
        match_value = unique_pred[col_ind[i]]
        TP = np.sum(cluster_values == match_value)
        all_indices = np.arange(len(pred_labels))
        non_equal_indices = np.setdiff1d(all_indices, equal_indices)
        FP = np.sum(pred_labels[non_equal_indices] == match_value)
        FN = np.sum(cluster_values != match_value)

        P = TP / (TP + FP) if TP + FP > 0 else 0
        R = TP / (TP + FN) if TP + FN > 0 else 0
        F1 = 2 * P * R / (P + R) if P + R > 0 else 0

        P_list.append(P)
        R_list.append(R)
        F1_list.append(F1)
        weight = len(equal_indices) / len(gt_labels)
        weights.append(weight)

    AP = np.sum(np.array(P_list) * np.array(weights))
    AR = np.sum(np.array(R_list) * np.array(weights))
    AF1 = np.sum(np.array(F1_list) * np.array(weights))

    return AP, AR, AF1


if __name__ == "__main__":
    gt_path = 'path/to/GT.txt'
    pred_path = 'path/to/predict.txt'
    gt_labels = np.loadtxt(gt_path, delimiter=" ").astype(np.int32)
    pred_labels = np.loadtxt(pred_path, delimiter=" ").astype(np.int32)
    ri, nmi = computeIndex(gt_labels, pred_labels)
    AP, AR, AF1 = calculate_AP_AR_AF1(gt_labels, pred_labels)

    print(f'our ri: {ri}, nmi: {nmi}\n')
    print(f'Weighted Precision (AP): {AP}')
    print(f'Weighted Recall (AR): {AR}')
    print(f'Weighted F1 Score (AF1): {AF1}')
