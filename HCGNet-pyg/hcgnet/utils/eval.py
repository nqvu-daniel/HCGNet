"""Evaluation utilities for HCGNet models."""
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

def compute_roc_auc(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute ROC-AUC score."""
    preds_np = predictions.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    return roc_auc_score(labels_np, preds_np)

def compute_pr_auc(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Precision-Recall AUC score."""
    preds_np = predictions.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    precision, recall, _ = precision_recall_curve(labels_np, preds_np)
    return auc(recall, precision)

def voting_based_eval(site_predictions: list, voting_radius: float = 5.0) -> dict:
    """
    Voting-based evaluation for site prediction.
    
    Args:
        site_predictions: List of dicts with 'xyz', 'preds', 'labels'
        voting_radius: Radius for spatial voting
        
    Returns:
        Dict with evaluation metrics
    """
    all_votes = []
    all_labels = []
    
    for pred_data in site_predictions:
        xyz = pred_data['xyz']  # (N, 3)
        preds = pred_data['preds']  # (N,)
        labels = pred_data['labels']  # (N,)
        
        # Simple distance-based voting (can be improved with KDTree)
        votes = torch.zeros_like(preds)
        for i in range(len(xyz)):
            dists = torch.norm(xyz - xyz[i], dim=-1)
            neighbors = dists < voting_radius
            votes[i] = preds[neighbors].mean()
        
        all_votes.append(votes)
        all_labels.append(labels)
    
    all_votes = torch.cat(all_votes)
    all_labels = torch.cat(all_labels)
    
    return {
        'roc_auc': compute_roc_auc(all_votes, all_labels),
        'pr_auc': compute_pr_auc(all_votes, all_labels)
    }
