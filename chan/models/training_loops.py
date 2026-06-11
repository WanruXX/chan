"""Reusable training loops extracted from the TAUEIM notebook."""

from __future__ import annotations

import copy
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from chan.models.training_config import SingleTrainConfig, TrainingContext, TransitionTrainConfig
from chan.models.training_datasets import create_dataloader_pair, create_dataloader_single
from chan.models.training_encoders import EvidenceEncoder
from chan.models.training_metrics import compute_binary_metrics, get_best_fold, summarize_cv_results
from chan.models.training_redundancy import compute_abs_corr_matrix_torch, compute_redundancy_score_parts_torch
from chan.models.ueim import TransitionFusionTwoUEIM, UnifiedEvidenceInteractionModel


def to_pos01(labels: torch.Tensor) -> torch.Tensor:
    labels = labels.float()
    if labels.numel() > 0 and labels.min() < 0:
        return (labels > 0).long()
    return (labels > 0.5).long()


def build_pair_targets(prev_labels: torch.Tensor, curr_labels: torch.Tensor, transition_type: str) -> torch.Tensor:
    prev_pos = to_pos01(prev_labels)
    curr_pos = to_pos01(curr_labels)
    targets = torch.full_like(prev_pos, -1)
    if transition_type == "t3_t1":
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0
        targets[(prev_pos == 0) & (curr_pos == 1)] = 1
    elif transition_type == "t3_t3":
        targets[(prev_pos == 1) & (curr_pos == 1)] = 0
        targets[(prev_pos == 1) & (curr_pos == 0)] = 1
    elif transition_type == "t1_t3":
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0
        targets[(prev_pos == 1) & (curr_pos == 1)] = 1
        targets[(prev_pos == 0) & (curr_pos == 1)] = 2
    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")
    if (targets < 0).any():
        raise ValueError(f"Found {int((targets < 0).sum().item())} invalid pair targets for {transition_type}")
    return targets.long()


def map_pair_probs_to_curr_positive_prob(pair_probs, transition_type: str):
    if transition_type == "t3_t1":
        return pair_probs[:, 1]
    if transition_type == "t3_t3":
        return pair_probs[:, 0]
    if transition_type == "t1_t3":
        return pair_probs[:, 1] + pair_probs[:, 2]
    raise ValueError(f"Unsupported transition_type: {transition_type}")


def get_default_pair_class_names(transition_type: str):
    if transition_type == "t3_t1":
        return ["+3,-1", "-3,+1"]
    if transition_type == "t3_t3":
        return ["+3,+3", "+3,-3"]
    if transition_type == "t1_t3":
        return ["+1,-3", "+1,+3", "-1,+3"]
    raise ValueError(f"Unsupported transition_type: {transition_type}")


def get_train_val_id_labels(labeled_idx: torch.Tensor, cfg, context: TrainingContext):
    if cfg.fixed_split:
        selected_idx = labeled_idx[:, 0] if labeled_idx.shape[1] == 2 else labeled_idx[:, 2]
        start_kid = int(context.start_kid)
        end_kid = int(context.end_kid)
        if torch.any((selected_idx < start_kid) | (selected_idx >= end_kid)):
            raise ValueError(f"selected_idx contains values outside [{start_kid}, {end_kid}).")
        chunk_labels = torch.div(selected_idx - start_kid, cfg.fixed_split_chunk_size, rounding_mode="floor").long()
        fold_labels = torch.remainder(chunk_labels, cfg.n_splits)
        positions = torch.arange(selected_idx.shape[0], device=selected_idx.device)
        return [(positions[fold_labels != fold], positions[fold_labels == fold]) for fold in range(cfg.n_splits)]

    from sklearn.model_selection import StratifiedKFold

    selected_idx = labeled_idx[:, 0].detach().cpu().numpy()
    labels = labeled_idx[:, 1].detach().cpu().numpy()
    splitter = StratifiedKFold(n_splits=cfg.n_splits, shuffle=cfg.shuffle, random_state=cfg.seed)
    return [(torch.as_tensor(train, device=labeled_idx.device), torch.as_tensor(val, device=labeled_idx.device)) for train, val in splitter.split(selected_idx, labels)]


def get_pos_weight(train_y: torch.Tensor) -> torch.Tensor:
    pos_count = (train_y == 1).sum()
    neg_count = (train_y == 0).sum()
    return neg_count.float() / pos_count.clamp(min=1).float()


def build_optimizer_and_scheduler(model, cfg):
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs) if cfg.scheduler == "cosine" else None
    return optimizer, scheduler


def set_redundancy_stage(model, stage: int):
    if stage not in {1, 2}:
        raise ValueError(f"Unsupported stage: {stage}")
    for name in ("corr_alpha_raw", "corr_prior_min_logit", "corr_prior_delta_logit", "recon_alpha_raw", "recon_prior_min_logit", "recon_prior_delta_logit"):
        if hasattr(model, name):
            getattr(model, name).requires_grad_(stage == 1)
    for name in ("redundancy_gate_logits", "rd_gate_min_delta_logit", "rd_gate_max_delta_logit"):
        if hasattr(model, name):
            getattr(model, name).requires_grad_(stage == 2)


def evaluate_model(model, dataloader):
    model.eval()
    logits_list, probs_list, targets_list = [], [], []
    with torch.no_grad():
        for x, targets in dataloader:
            logits = model(x).view(-1)
            logits_list.append(logits.detach().cpu().numpy())
            probs_list.append(torch.sigmoid(logits).detach().cpu().numpy())
            targets_list.append(targets.detach().cpu().numpy())
    logits = np.concatenate(logits_list)
    probs = np.concatenate(probs_list)
    targets = np.concatenate(targets_list)
    return {"logits": logits, "probs": probs, "targets": targets, "metrics": compute_binary_metrics(targets, probs)}


def train_epoch(cfg, model, dataloader, criterion, optimizer, scheduler, corr_tensor=None):
    model.train()
    losses = []
    for x, targets in dataloader:
        optimizer.zero_grad()
        logits = model(x).view(-1)
        loss = criterion(logits, targets.float())
        loss_terms = (
            (cfg.lambda_interaction_l1, "interaction_l1_loss"),
            (cfg.lambda_feature_l2, "feature_l2_loss"),
            (cfg.lambda_smoothness, "smoothness_loss"),
            (cfg.lambda_corr_prior, "corr_prior_loss"),
            (cfg.lambda_recon_prior, "recon_prior_loss"),
            (cfg.lambda_rd_gate_bounds, "rd_gate_bounds_loss"),
            (cfg.lambda_gate_adjust, "gate_adjustment_loss"),
        )
        for weight, method_name in loss_terms:
            if weight > 0 and hasattr(model, method_name):
                loss = loss + weight * getattr(model, method_name)()
        if corr_tensor is not None and cfg.lambda_corr_penalty > 0 and hasattr(model, "correlation_penalty"):
            loss = loss + cfg.lambda_corr_penalty * model.correlation_penalty(corr_tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def train_one_fold(train_ids_y, val_ids_y, cfg: SingleTrainConfig, context: TrainingContext, fold_i=None, stage: int = 1, init_state_dict=None):
    encoder = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 1], cfg.type_name, cfg.task_name, context)
    train_loader = create_dataloader_single(train_ids_y, encoder, cfg.mode, cfg.batch_size, shuffle=True)
    val_loader = create_dataloader_single(val_ids_y, encoder, cfg.mode, cfg.batch_size, shuffle=False) if cfg.do_eval and val_ids_y is not None else None
    score_parts = compute_redundancy_score_parts_torch(train_loader.dataset.x, ridge=cfg.recon_score_ridge, recon_mode=cfg.recon_score_mode)
    model = UnifiedEvidenceInteractionModel(
        num_features=train_loader.dataset.x.shape[1], mode=cfg.mode, use_confidence_gate=(cfg.mode == "cse"),
        confidence_num_bins=cfg.confidence_num_bins, cf_gate_min=cfg.cf_gate_min, cf_gate_max=cfg.cf_gate_max,
        clip_woe=cfg.clip_woe, corr_scores=score_parts["corr_score"], reconstructability_scores=score_parts["recon_used_score"],
        learn_corr_prior=cfg.learn_corr_prior, corr_init_alpha=cfg.corr_init_alpha, corr_init_prior_min=cfg.corr_init_prior_min,
        corr_init_prior_max=cfg.corr_init_prior_max, learn_recon_prior=cfg.learn_recon_prior, recon_init_alpha=cfg.recon_init_alpha,
        recon_init_prior_min=cfg.recon_init_prior_min, recon_init_prior_max=cfg.recon_init_prior_max,
        learn_redundancy_gate=cfg.learn_redundancy_gate, rd_gate_min=cfg.rd_gate_min, rd_gate_max=cfg.rd_gate_max,
        learn_rd_gate_bounds=cfg.learn_rd_gate_bounds, rd_gate_bound_max_delta=cfg.rd_gate_bound_max_delta,
    ).to(context.device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)
    set_redundancy_stage(model, stage)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    pos_weight = get_pos_weight(train_ids_y[:, 1]).to(context.device) if cfg.pos_weight is None else torch.tensor([cfg.pos_weight], dtype=torch.float32, device=context.device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    corr_tensor = compute_abs_corr_matrix_torch(train_loader.dataset.x) if cfg.lambda_corr_penalty > 0 else None
    train_losses = []
    best_metric, best_epoch, best_state, patience_counter = -np.inf, -1, None, 0
    for epoch in tqdm(range(cfg.epochs), desc=f"[{cfg.mode}] Fold {fold_i}" if fold_i is not None else cfg.mode, ncols=100, leave=True):
        train_loss = train_epoch(cfg, model, train_loader, criterion, optimizer, scheduler, corr_tensor)
        train_losses.append(train_loss)
        if val_loader is None:
            continue
        metrics = evaluate_model(model, val_loader)["metrics"]
        monitor_value = metrics[cfg.monitor_metric]
        if monitor_value > best_metric:
            best_metric, best_epoch, best_state, patience_counter = monitor_value, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            patience_counter += 1
        if patience_counter >= cfg.early_stopping_patience:
            break
    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        results = evaluate_model(model, val_loader)
        return {"evd_encoder": encoder, "model": model, "model_state_dict": copy.deepcopy(model.state_dict()), "train_losses": train_losses, "results": results, "best_epoch": best_epoch, "fold": fold_i, "stage": stage, **score_parts}
    return {"evd_encoder": encoder.dump_cpu(), "model": copy.deepcopy(model).cpu(), "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "train_losses": train_losses, "stage": stage}


def train_one_fold_two_stage(train_ids_y, val_ids_y, cfg: SingleTrainConfig, context: TrainingContext, fold_i=None):
    cfg_stage1 = copy.deepcopy(cfg)
    cfg_stage1.epochs, cfg_stage1.lr = cfg.epochs_stage1, cfg.lr_stage1
    cfg_stage1.learn_redundancy_gate = False
    cfg_stage1.learn_rd_gate_bounds = False
    stage1 = train_one_fold(train_ids_y, val_ids_y, cfg_stage1, context, fold_i=fold_i, stage=1)
    cfg_stage2 = copy.deepcopy(cfg)
    cfg_stage2.epochs, cfg_stage2.lr = cfg.epochs_stage2, cfg.lr_stage2
    cfg_stage2.learn_corr_prior = False
    cfg_stage2.learn_recon_prior = False
    stage2 = train_one_fold(train_ids_y, val_ids_y, cfg_stage2, context, fold_i=fold_i, stage=2, init_state_dict=stage1["model_state_dict"])
    return {"stage1": stage1, "stage2": stage2, "final": stage2}


def build_single_labeled_indices(context: TrainingContext, transition_type: str, cfg: SingleTrainConfig):
    if cfg.task_name == "if_succ":
        return context.metadata[transition_type]["id_labels"][:, 2:4]
    if cfg.task_name == "if_succ_flip":
        labeled = context.metadata[transition_type]["id_labels"][:, 2:4].clone()
        labeled[:, 1] = -labeled[:, 1] + 1
        return labeled
    if context.ml_fx_scores_signed is None:
        raise ValueError("ml_fx_scores_signed is required for sig_succ and big_fail labels.")
    source = context.metadata[transition_type]["id_labels"]
    if cfg.task_name == "sig_succ":
        idx = source[source[:, 3] == 1, 2]
        labels = (context.ml_fx_scores_signed[idx.long() - 1] > 1).int()
    elif cfg.task_name == "big_fail":
        idx = source[source[:, 3] == 0, 2]
        labels = (context.ml_fx_scores_signed[idx.long() - 1] > 0.3).int()
    else:
        raise ValueError(f"Unsupported task_name: {cfg.task_name}")
    return torch.stack((idx, labels), dim=1)


def train_single_full(cfg: SingleTrainConfig, context: TrainingContext, transition_type: str):
    if not cfg.model_save_path:
        raise ValueError("cfg.model_save_path is required for full training.")
    labeled_idx = build_single_labeled_indices(context, transition_type, cfg)
    artifacts = train_one_fold_two_stage(labeled_idx, None, cfg, context) if cfg.two_stage_redundancy else train_one_fold(labeled_idx, None, cfg, context)
    results = {"cfg": asdict(cfg), "results": artifacts["final"] if "final" in artifacts else artifacts}
    save_artifact(results, cfg.model_save_path)
    return results


def train_single_cv(cfgs: list[SingleTrainConfig], context: TrainingContext, transition_type: str):
    labeled_idx = build_single_labeled_indices(context, transition_type, cfgs[0])
    splits = get_train_val_id_labels(labeled_idx, cfgs[0], context)
    results = [{"folds": []} for _ in cfgs]
    for fold, (train_pos, val_pos) in enumerate(splits):
        for cfg_idx, cfg in enumerate(cfgs):
            artifacts = train_one_fold_two_stage(labeled_idx[train_pos], labeled_idx[val_pos], cfg, context, fold_i=fold) if cfg.two_stage_redundancy else train_one_fold(labeled_idx[train_pos], labeled_idx[val_pos], cfg, context, fold_i=fold)
            results[cfg_idx]["folds"].append(artifacts)
    for cfg_idx, cfg in enumerate(cfgs):
        folds = [fold["final"] for fold in results[cfg_idx]["folds"]] if cfg.two_stage_redundancy else results[cfg_idx]["folds"]
        results[cfg_idx]["summary"] = summarize_cv_results(folds)
        results[cfg_idx]["cfg"] = asdict(cfg)
        results[cfg_idx]["best_fold"] = get_best_fold(folds, cfg)
        if cfg.model_save_path:
            save_artifact(results[cfg_idx], cfg.model_save_path)
    return results


def build_transition_model(cfg: TransitionTrainConfig, fold_i=None):
    def select(model_or_models):
        if fold_i is None or not isinstance(model_or_models, (list, tuple)):
            return model_or_models
        return model_or_models[fold_i]
    prev_model = select(cfg.pretrained_prev_models)
    prev_self_model = select(cfg.pretrained_prev_self_models)
    curr_model = select(cfg.pretrained_curr_models)
    if prev_model is None or prev_self_model is None or curr_model is None:
        raise ValueError("Transition training requires pretrained_prev_models, pretrained_prev_self_models, and pretrained_curr_models.")
    return TransitionFusionTwoUEIM(
        prev_model=prev_model, prev_self_model=prev_self_model, curr_model=curr_model, transition_type=cfg.transition_type,
        use_prev_logit=cfg.use_prev_logit, use_curr_logit=cfg.use_curr_logit, use_summary_stats=cfg.use_summary_stats,
        use_transition_specific_stats=cfg.use_transition_specific_stats, use_empirical_priors=cfg.use_empirical_priors,
        empirical_pair_priors=cfg.empirical_pair_priors, use_prev_contrib=cfg.use_prev_contrib, use_curr_contrib=cfg.use_curr_contrib,
        use_prev_self_logit=cfg.use_prev_self_logit, use_prev_self_contrib=cfg.use_prev_self_contrib, known_hidden=cfg.known_hidden,
        fusion_hidden=cfg.fusion_hidden, dropout=cfg.dropout, use_layernorm=cfg.use_layernorm,
    )


def set_backbone_trainable(model, train_prev: bool, train_curr: bool, train_prev_self: bool = True):
    for param in model.prev_model.parameters():
        param.requires_grad = train_prev
    for param in model.curr_model.parameters():
        param.requires_grad = train_curr
    for param in model.prev_self_model.parameters():
        param.requires_grad = train_prev_self


def evaluate_transition_aware_ueim(model, loader, transition_type: str):
    model.eval()
    res = {"curr_binary_logits": [], "curr_binary_probs": [], "pair_logits": [], "pair_probs": [], "pair_preds": [], "pair_targets": [], "curr_targets": []}
    with torch.no_grad():
        for x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels in loader:
            out = model(x_prev=x_prev, x_prev_self=x_prev_self, x_curr=x_curr, prev_label_known=prev_label_known)
            pair_probs = torch.softmax(out["pair_logits"], dim=-1)
            res["curr_binary_logits"].append(out["curr_binary_logit"].detach().cpu().numpy())
            res["curr_binary_probs"].append(torch.sigmoid(out["curr_binary_logit"]).detach().cpu().numpy())
            res["pair_logits"].append(out["pair_logits"].detach().cpu().numpy())
            res["pair_probs"].append(pair_probs.detach().cpu().numpy())
            res["pair_preds"].append(torch.argmax(pair_probs, dim=-1).detach().cpu().numpy())
            res["pair_targets"].append(build_pair_targets(prev_labels, curr_labels, transition_type).detach().cpu().numpy())
            res["curr_targets"].append(curr_labels.detach().cpu().numpy())
    for key in list(res):
        res[key] = np.concatenate(res[key])
    res["logits"] = res["curr_binary_logits"]
    res["probs"] = res["curr_binary_probs"]
    res["targets"] = res["curr_targets"]
    res["metrics"] = compute_binary_metrics(res["targets"], res["probs"])
    class_names = get_default_pair_class_names(transition_type)
    res["pair_metrics"] = classification_report(res["pair_targets"], res["pair_preds"], labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0)
    res["pair_confusion_matrix"] = confusion_matrix(res["pair_targets"], res["pair_preds"], labels=list(range(len(class_names))))
    res["pair_class_names"] = class_names
    return res


def train_transition_one_epoch(cfg, model, dataloader, criterion_main, criterion_aux, optimizer, scheduler):
    model.train()
    losses, main_losses, aux_losses = [], [], []
    for x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels in dataloader:
        optimizer.zero_grad()
        out = model(x_prev=x_prev, x_prev_self=x_prev_self, x_curr=x_curr, prev_label_known=prev_label_known)
        loss_main = criterion_main(out["curr_binary_logit"], curr_labels.float())
        loss_aux = criterion_aux(out["pair_logits"], build_pair_targets(prev_labels, curr_labels, cfg.transition_type))
        loss = loss_main + cfg.aux_pair_loss_weight * loss_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.item()))
        main_losses.append(float(loss_main.item()))
        aux_losses.append(float(loss_aux.item()))
    return {"loss": float(np.mean(losses)), "loss_main": float(np.mean(main_losses)), "loss_aux": float(np.mean(aux_losses))}


def train_transition_one_fold(train_ids_y, val_ids_y, cfg: TransitionTrainConfig, context: TrainingContext, fold_i=None, stage: int = 1, init_state_dict=None):
    encoder_prev = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 3], cfg.prev_type, "if_succ", context)
    encoder_prev_self = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 1], cfg.prev_type, "if_succ", context)
    encoder_curr = EvidenceEncoder(train_ids_y[:, 2], train_ids_y[:, 3], cfg.curr_type, "if_succ", context)
    train_loader = create_dataloader_pair(train_ids_y, encoder_prev, encoder_prev_self, encoder_curr, cfg.mode, cfg.batch_size, shuffle=True)
    val_loader = create_dataloader_pair(val_ids_y, encoder_prev, encoder_prev_self, encoder_curr, cfg.mode, cfg.batch_size, shuffle=False) if cfg.do_eval and val_ids_y is not None else None
    model = build_transition_model(cfg, fold_i=fold_i).to(context.device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)
    set_backbone_trainable(model, not cfg.freeze_prev_stage1, not cfg.freeze_curr_stage1, not cfg.freeze_prev_self_stage1) if stage == 1 else set_backbone_trainable(model, True, True, True)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    pos_weight = get_pos_weight(train_ids_y[:, 3]).to(context.device) if cfg.pos_weight is None else torch.tensor([cfg.pos_weight], dtype=torch.float32, device=context.device)
    criterion_main = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if cfg.class_weights is None:
        pair_targets = build_pair_targets(train_ids_y[:, 1], train_ids_y[:, 3], cfg.transition_type)
        counts = torch.bincount(pair_targets, minlength=cfg.get_num_classes()).float()
        class_weights = (counts.sum() / counts.clamp_min(1.0))
        class_weights = (class_weights / class_weights.mean()).to(context.device)
    else:
        class_weights = torch.tensor(cfg.class_weights, dtype=torch.float32, device=context.device)
    criterion_aux = torch.nn.CrossEntropyLoss(weight=class_weights)
    train_losses = []
    best_metric, best_epoch, best_state, patience_counter = -np.inf, -1, None, 0
    for epoch in tqdm(range(cfg.epochs), desc=f"[{cfg.mode}] Fold {fold_i}" if fold_i is not None else cfg.mode, ncols=100, leave=True):
        loss_dict = train_transition_one_epoch(cfg, model, train_loader, criterion_main, criterion_aux, optimizer, scheduler)
        train_losses.append(loss_dict)
        if val_loader is None:
            continue
        metrics = evaluate_transition_aware_ueim(model, val_loader, cfg.transition_type)["metrics"]
        monitor_value = metrics[cfg.monitor_metric]
        if monitor_value > best_metric:
            best_metric, best_epoch, best_state, patience_counter = monitor_value, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            patience_counter += 1
        if patience_counter >= cfg.early_stopping_patience:
            break
    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        results = evaluate_transition_aware_ueim(model, val_loader, cfg.transition_type)
        return {"encoder_prev": encoder_prev, "encoder_prev_self": encoder_prev_self, "encoder_curr": encoder_curr, "model": model, "model_state_dict": copy.deepcopy(model.state_dict()), "train_losses": train_losses, "results": results, "best_epoch": best_epoch, "fold": fold_i, "stage": stage}
    return {"encoder_prev": encoder_prev.dump_cpu(), "encoder_prev_self": encoder_prev_self.dump_cpu(), "encoder_curr": encoder_curr.dump_cpu(), "model": copy.deepcopy(model).cpu(), "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "train_losses": train_losses, "stage": stage}


def train_transition_one_fold_two_stage(train_ids_y, val_ids_y, cfg: TransitionTrainConfig, context: TrainingContext, fold_i=None):
    cfg_stage1 = copy.deepcopy(cfg)
    cfg_stage1.epochs, cfg_stage1.lr = cfg.epochs_stage1, cfg.lr_stage1
    stage1 = train_transition_one_fold(train_ids_y, val_ids_y, cfg_stage1, context, fold_i=fold_i, stage=1)
    cfg_stage2 = copy.deepcopy(cfg)
    cfg_stage2.epochs, cfg_stage2.lr = cfg.epochs_stage2, cfg.lr_stage2
    stage2 = train_transition_one_fold(train_ids_y, val_ids_y, cfg_stage2, context, fold_i=fold_i, stage=2, init_state_dict=stage1["model_state_dict"])
    return {"stage1": stage1, "stage2": stage2, "final": stage2}


def train_transition_full(cfg: TransitionTrainConfig, context: TrainingContext):
    if not cfg.model_save_path:
        raise ValueError("cfg.model_save_path is required for full transition training.")
    labeled_idx = context.metadata[cfg.transition_type]["id_labels"].clone()
    artifacts = train_transition_one_fold_two_stage(labeled_idx, None, cfg, context) if cfg.two_stage_tuning else train_transition_one_fold(labeled_idx, None, cfg, context)
    results = {"cfg": asdict(cfg), "results": artifacts["final"] if "final" in artifacts else artifacts}
    save_artifact(results, cfg.model_save_path)
    return results


def save_artifact(results: dict, model_save_path: str):
    path = Path(model_save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".pkl").open("wb") as file:
        pickle.dump(results, file)
    torch.save(results["results"]["model_state_dict"], path.with_suffix(".pth"))
