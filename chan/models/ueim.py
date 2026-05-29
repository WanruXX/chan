

from typing import Optional, cast

import torch
from torch import nn
import torch.nn.functional as F


class UnifiedEvidenceInteractionModel(nn.Module):
    """
    Unified tabular evidence model with:

    1. confidence gate for CSE
    2. correlation-based redundancy prior gate
    3. reconstructability-based redundancy prior gate
    4. optional per-feature learned correction
    5. optional learnable stage-2 gate bounds

    Contribution:
        m_i = corr_prior_gate_i * recon_prior_gate_i * learned_rd_gate_i
              * feature_scale_i * x_i_eff + feature_bias_i

    Final:
        logit = output_bias + sum_i m_i + 0.5 * sum_ij W_ij m_i m_j
    """
    def __init__(
        self,
        num_features: int,
        mode: str = "cse",
        use_confidence_gate: bool = True,
        confidence_num_bins: int = 50,
        cf_gate_min: float = 0.5,
        cf_gate_max: float = 2.0,
        clip_woe: Optional[float] = 4.0,
        corr_scores: Optional[torch.Tensor] = None,
        reconstructability_scores: Optional[torch.Tensor] = None,
        learn_corr_prior: bool = True,
        corr_init_alpha: float = 1.0,
        corr_init_prior_min: float = 0.7,
        corr_init_prior_max: float = 1.0,
        learn_recon_prior: bool = True,
        recon_init_alpha: float = 1.0,
        recon_init_prior_min: float = 0.7,
        recon_init_prior_max: float = 1.0,
        learn_redundancy_gate: bool = False,
        rd_gate_min: float = 0.9,
        rd_gate_max: float = 1.1,
        learn_rd_gate_bounds: bool = False,
        rd_gate_bound_max_delta: float = 0.25,
    ):
        super().__init__()
        assert mode in ["cse", "woe"]
        assert corr_init_prior_min <= corr_init_prior_max <= 1.0
        assert recon_init_prior_min <= recon_init_prior_max <= 1.0
        assert rd_gate_min <= 1.0 <= rd_gate_max

        self.num_features = num_features
        self.mode = mode
        self.use_confidence_gate = use_confidence_gate and (mode == "cse")
        self.confidence_num_bins = confidence_num_bins
        self.cf_gate_min = cf_gate_min
        self.cf_gate_max = cf_gate_max
        self.clip_woe = clip_woe

        self.learn_corr_prior = learn_corr_prior
        self.learn_recon_prior = learn_recon_prior
        self.learn_redundancy_gate = learn_redundancy_gate
        self.learn_rd_gate_bounds = learn_rd_gate_bounds
        self.rd_gate_bound_max_delta = float(rd_gate_bound_max_delta)

        self.feature_scale = nn.Parameter(torch.ones(num_features))
        self.feature_bias = nn.Parameter(torch.zeros(num_features))
        self.output_bias = nn.Parameter(torch.tensor(0.0))
        self.interaction = nn.Parameter(torch.zeros(num_features, num_features))

        if corr_scores is None:
            corr_scores = torch.zeros(num_features, dtype=torch.float32)
        if reconstructability_scores is None:
            reconstructability_scores = torch.zeros(num_features, dtype=torch.float32)

        self.register_buffer("corr_scores", corr_scores.float())
        self.register_buffer("reconstructability_scores", reconstructability_scores.float())

        # ---------- corr prior params ----------
        self.corr_alpha_raw = nn.Parameter(self._inv_softplus_init(corr_init_alpha))
        self.corr_prior_min_logit = nn.Parameter(self._logit_init(corr_init_prior_min))
        self.corr_prior_delta_logit = nn.Parameter(
            self._delta_logit_init(corr_init_prior_min, corr_init_prior_max)
        )

        if not self.learn_corr_prior:
            self.corr_alpha_raw.requires_grad_(False)
            self.corr_prior_min_logit.requires_grad_(False)
            self.corr_prior_delta_logit.requires_grad_(False)

        # ---------- reconstructability prior params ----------
        self.recon_alpha_raw = nn.Parameter(self._inv_softplus_init(recon_init_alpha))
        self.recon_prior_min_logit = nn.Parameter(self._logit_init(recon_init_prior_min))
        self.recon_prior_delta_logit = nn.Parameter(
            self._delta_logit_init(recon_init_prior_min, recon_init_prior_max)
        )

        if not self.learn_recon_prior:
            self.recon_alpha_raw.requires_grad_(False)
            self.recon_prior_min_logit.requires_grad_(False)
            self.recon_prior_delta_logit.requires_grad_(False)

        # ---------- stage-2 per-feature correction ----------
        if self.learn_redundancy_gate:
            self.redundancy_gate_logits = nn.Parameter(torch.zeros(num_features))

        # ---------- optional learnable stage-2 gate bounds ----------
        init_a_frac = (1.0 - float(rd_gate_min)) / max(self.rd_gate_bound_max_delta, 1e-8)
        init_b_frac = (float(rd_gate_max) - 1.0) / max(self.rd_gate_bound_max_delta, 1e-8)
        init_a_frac = min(max(init_a_frac, 1e-4), 1 - 1e-4)
        init_b_frac = min(max(init_b_frac, 1e-4), 1 - 1e-4)

        self.rd_gate_min_delta_logit = nn.Parameter(
            torch.logit(torch.tensor(init_a_frac)).clone().detach()
        )
        self.rd_gate_max_delta_logit = nn.Parameter(
            torch.logit(torch.tensor(init_b_frac)).clone().detach()
        )

        if not self.learn_rd_gate_bounds:
            self.rd_gate_min_delta_logit.requires_grad_(False)
            self.rd_gate_max_delta_logit.requires_grad_(False)

        if self.use_confidence_gate:
            self.confidence_embed = nn.Embedding(confidence_num_bins, 1)
            centers = torch.linspace(0.0, 1.0, confidence_num_bins)
            init_gate = 1.0 + 0.5 * centers
            init_norm = (init_gate - cf_gate_min) / (cf_gate_max - cf_gate_min)
            init_norm = torch.clamp(init_norm, 1e-4, 1 - 1e-4)
            init_logit = torch.logit(init_norm)
            self.confidence_embed.weight = nn.Parameter(init_logit.unsqueeze(1))

    # ---------- init helpers ----------
    def _inv_softplus_init(self, x: float) -> torch.Tensor:
        x = max(float(x), 1e-6)
        return torch.log(torch.exp(torch.tensor(x)) - 1.0).clone().detach()

    def _logit_init(self, x: float) -> torch.Tensor:
        x = float(x)
        x = min(max(x, 1e-4), 1 - 1e-4)
        return torch.logit(torch.tensor(x)).clone().detach()

    def _delta_logit_init(self, prior_min: float, prior_max: float) -> torch.Tensor:
        if prior_max <= prior_min + 1e-6:
            frac = 1e-4
        else:
            frac = (prior_max - prior_min) / (1.0 - prior_min)
            frac = min(max(frac, 1e-4), 1 - 1e-4)
        return torch.logit(torch.tensor(frac)).clone().detach()

    # ---------- confidence gate ----------
    def discretize_confidence(self, x: torch.Tensor) -> torch.Tensor:
        strength = torch.abs(x)
        strength = torch.clamp(strength, 0.0, 1.0)
        idx = (strength * (self.confidence_num_bins - 1)).long()
        idx = torch.clamp(idx, 0, self.confidence_num_bins - 1)
        return idx

    def get_confidence_gate(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.discretize_confidence(x)
        raw = self.confidence_embed(idx).squeeze(-1)
        gate = self.cf_gate_min + (self.cf_gate_max - self.cf_gate_min) * torch.sigmoid(raw)
        return gate

    def preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "woe" and self.clip_woe is not None:
            x = torch.clamp(x, -self.clip_woe, self.clip_woe)
        return x

    # ---------- generic prior mapping ----------
    def _get_prior_alpha(self, raw_param: torch.Tensor) -> torch.Tensor:
        return F.softplus(raw_param)

    def _get_prior_min(self, min_logit: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(min_logit)

    def _get_prior_max(self, min_logit: torch.Tensor, delta_logit: torch.Tensor) -> torch.Tensor:
        prior_min = self._get_prior_min(min_logit)
        delta_frac = torch.sigmoid(delta_logit)
        return prior_min + (1.0 - prior_min) * delta_frac

    def _score_to_gate(
        self,
        scores: torch.Tensor,
        alpha_raw: torch.Tensor,
        prior_min_logit: torch.Tensor,
        prior_delta_logit: torch.Tensor,
    ) -> torch.Tensor:
        alpha = self._get_prior_alpha(alpha_raw)
        prior_min = self._get_prior_min(prior_min_logit)
        prior_max = self._get_prior_max(prior_min_logit, prior_delta_logit)
        return prior_min + (prior_max - prior_min) * torch.exp(-alpha * scores)

    # ---------- corr prior ----------
    def get_corr_alpha(self) -> torch.Tensor:
        return self._get_prior_alpha(self.corr_alpha_raw)

    def get_corr_prior_min(self) -> torch.Tensor:
        return self._get_prior_min(self.corr_prior_min_logit)

    def get_corr_prior_max(self) -> torch.Tensor:
        return self._get_prior_max(self.corr_prior_min_logit, self.corr_prior_delta_logit)

    def get_corr_prior_gate(self) -> torch.Tensor:
        return self._score_to_gate(
            cast(torch.Tensor, self.corr_scores),
            self.corr_alpha_raw,
            self.corr_prior_min_logit,
            self.corr_prior_delta_logit,
        )

    # ---------- recon prior ----------
    def get_recon_alpha(self) -> torch.Tensor:
        return self._get_prior_alpha(self.recon_alpha_raw)

    def get_recon_prior_min(self) -> torch.Tensor:
        return self._get_prior_min(self.recon_prior_min_logit)

    def get_recon_prior_max(self) -> torch.Tensor:
        return self._get_prior_max(self.recon_prior_min_logit, self.recon_prior_delta_logit)

    def get_recon_prior_gate(self) -> torch.Tensor:
        return self._score_to_gate(
            cast(torch.Tensor, self.reconstructability_scores),
            self.recon_alpha_raw,
            self.recon_prior_min_logit,
            self.recon_prior_delta_logit,
        )

    # ---------- combined prior ----------
    def get_prior_redundancy_gate(self) -> torch.Tensor:
        return self.get_corr_prior_gate() * self.get_recon_prior_gate()

    # ---------- optional learnable stage-2 gate bounds ----------
    def get_rd_gate_min(self) -> torch.Tensor:
        a = self.rd_gate_bound_max_delta * torch.sigmoid(self.rd_gate_min_delta_logit)
        return 1.0 - a

    def get_rd_gate_max(self) -> torch.Tensor:
        b = self.rd_gate_bound_max_delta * torch.sigmoid(self.rd_gate_max_delta_logit)
        return 1.0 + b

    # ---------- stage-2 per-feature correction ----------
    def get_learned_redundancy_gate(self) -> torch.Tensor:
        if not self.learn_redundancy_gate:
            return torch.ones(
                self.num_features,
                device=self.feature_scale.device,
                dtype=self.feature_scale.dtype,
            )

        rd_gate_min = self.get_rd_gate_min()
        rd_gate_max = self.get_rd_gate_max()
        return rd_gate_min + (rd_gate_max - rd_gate_min) * torch.sigmoid(self.redundancy_gate_logits)

    def get_effective_redundancy_gate(self) -> torch.Tensor:
        return self.get_prior_redundancy_gate() * self.get_learned_redundancy_gate()

    # ---------- main forward ----------
    def get_feature_contributions(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess_input(x)

        if self.use_confidence_gate:
            x_eff = x * self.get_confidence_gate(x)
        else:
            x_eff = x

        x_eff = x_eff * self.get_effective_redundancy_gate().unsqueeze(0)
        contrib = x_eff * self.feature_scale.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        return contrib

    def get_interaction_matrix(self) -> torch.Tensor:
        W = 0.5 * (self.interaction + self.interaction.t())
        W = W - torch.diag(torch.diag(W))
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contrib = self.get_feature_contributions(x)
        main_logit = contrib.sum(dim=-1)

        W = self.get_interaction_matrix()
        interaction_logit = 0.5 * torch.sum((contrib @ W) * contrib, dim=-1)

        logits = self.output_bias + main_logit + interaction_logit
        return logits

    # ---------- losses ----------
    def smoothness_loss(self) -> torch.Tensor:
        if not self.use_confidence_gate:
            return torch.tensor(0.0, device=self.feature_scale.device)
        w = self.confidence_embed.weight.squeeze(-1)
        return ((w[1:] - w[:-1]) ** 2).mean()

    def interaction_l1_loss(self) -> torch.Tensor:
        W = self.get_interaction_matrix()
        return W.abs().mean()

    def feature_l2_loss(self) -> torch.Tensor:
        return (self.feature_scale ** 2).mean()

    def corr_prior_loss(self) -> torch.Tensor:
        alpha = self.get_corr_alpha()
        prior_min = self.get_corr_prior_min()
        prior_max = self.get_corr_prior_max()
        return (alpha - 1.0) ** 2 + (prior_min - 0.7) ** 2 + (prior_max - 1.0) ** 2

    def recon_prior_loss(self) -> torch.Tensor:
        alpha = self.get_recon_alpha()
        prior_min = self.get_recon_prior_min()
        prior_max = self.get_recon_prior_max()
        return (alpha - 1.0) ** 2 + (prior_min - 0.7) ** 2 + (prior_max - 1.0) ** 2

    def rd_gate_bounds_loss(self) -> torch.Tensor:
        if not self.learn_rd_gate_bounds:
            return torch.tensor(0.0, device=self.feature_scale.device)
        rd_gate_min = self.get_rd_gate_min()
        rd_gate_max = self.get_rd_gate_max()
        return (1.0 - rd_gate_min) ** 2 + (rd_gate_max - 1.0) ** 2

    def gate_adjustment_loss(self) -> torch.Tensor:
        if not self.learn_redundancy_gate:
            return torch.tensor(0.0, device=self.feature_scale.device)
        learned_gate = self.get_learned_redundancy_gate()
        return ((learned_gate - 1.0) ** 2).mean()

    def correlation_penalty(self, corr_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        if corr_matrix is None:
            return torch.tensor(0.0, device=self.feature_scale.device)
        W = self.get_interaction_matrix()
        C = corr_matrix.to(W.device)
        C = C - torch.diag(torch.diag(C))
        return (C * W.abs()).mean()


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0, use_layernorm=False):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TransitionFusionTwoUEIM(nn.Module):
    """
    Multitask model with explicit previous-branch reliability gate.

    Branches:
      prev_model       : previous features -> current target evidence
      prev_self_model  : previous features -> previous target evidence
      curr_model       : current features -> current target evidence

    prev_label_known semantics:
      - binary indicator
      - if == 1, previous true label is known positive
      - used to estimate reliability of previous-derived signals
    """

    def __init__(
        self,
        prev_model,
        prev_self_model,
        curr_model,
        transition_type,
        use_prev_logit=True,
        use_curr_logit=True,
        use_summary_stats=True,
        use_transition_specific_stats=False,
        use_empirical_priors=False,
        empirical_pair_priors=None,
        use_prev_contrib=False,
        use_curr_contrib=False,
        use_prev_self_logit=True,
        use_prev_self_contrib=False,
        known_hidden=8,
        fusion_hidden=64,
        dropout=0.0,
        use_layernorm=False,
    ):
        super().__init__()

        self.prev_model = prev_model
        self.prev_self_model = prev_self_model
        self.curr_model = curr_model
        self.transition_type = transition_type

        self.use_prev_logit = use_prev_logit
        self.use_curr_logit = use_curr_logit
        self.use_summary_stats = use_summary_stats

        self.use_transition_specific_stats = use_transition_specific_stats
        self.use_empirical_priors = use_empirical_priors

        self.use_prev_contrib = use_prev_contrib
        self.use_curr_contrib = use_curr_contrib
        self.use_prev_self_logit = use_prev_self_logit
        self.use_prev_self_contrib = use_prev_self_contrib

        self.prev_num_features = prev_model.num_features
        self.prev_self_num_features = prev_self_model.num_features
        self.curr_num_features = curr_model.num_features

        self.num_pair_classes = 2 if transition_type in ["t3_t1", "t3_t3"] else 3

        # main coherence stats: prev->curr target and curr->curr target
        self.summary_dim = 10

        self.known_state_encoder = MLPBlock(
            in_dim=1,
            hidden_dim=known_hidden,
            out_dim=known_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )

        # reliability gate from previous-self prediction + known flag
        # inputs:
        #   prev_self_logit
        #   sigmoid(prev_self_logit)
        #   abs(prev_self_logit)
        #   prev_label_known
        self.prev_reliability_mlp = MLPBlock(
            in_dim=4,
            hidden_dim=max(8, fusion_hidden // 2),
            out_dim=max(8, fusion_hidden // 2),
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.prev_reliability_head = nn.Linear(max(8, fusion_hidden // 2), 1)

        # ----- main binary head input -----
        main_in_dim = 0
        if self.use_prev_logit:
            main_in_dim += 1
        if self.use_curr_logit:
            main_in_dim += 1
        if self.use_summary_stats:
            main_in_dim += self.summary_dim
        if self.use_prev_contrib:
            main_in_dim += self.prev_num_features
        if self.use_curr_contrib:
            main_in_dim += self.curr_num_features
        main_in_dim += 1  # reliability scalar

        self.main_fusion = MLPBlock(
            in_dim=main_in_dim,
            hidden_dim=fusion_hidden,
            out_dim=fusion_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.main_weight_head = nn.Linear(fusion_hidden, 2)
        self.main_delta_head = nn.Linear(fusion_hidden, 1)
        self.main_gate_head = nn.Linear(fusion_hidden, 1)

        # ----- auxiliary pair head input -----
        aux_in_dim = known_hidden
        aux_in_dim += 1  # prev_self_logit_eff
        aux_in_dim += 1  # curr_logit
        aux_in_dim += 1  # reliability scalar
        aux_in_dim += 4  # prev_self_prob_eff, curr_prob, abs_prev_self_logit_eff, abs_curr_logit
        if self.use_prev_self_contrib:
            aux_in_dim += self.prev_self_num_features
        if self.use_curr_contrib:
            aux_in_dim += self.curr_num_features

        self.aux_fusion = MLPBlock(
            in_dim=aux_in_dim,
            hidden_dim=fusion_hidden,
            out_dim=fusion_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.aux_classifier = nn.Linear(fusion_hidden, self.num_pair_classes)

    def build_main_summary_stats(self, prev_logit, curr_logit):
        prev_prob = torch.sigmoid(prev_logit)
        curr_prob = torch.sigmoid(curr_logit)

        mean_logit = 0.5 * (prev_logit + curr_logit)
        diff_logit = curr_logit - prev_logit
        abs_diff_logit = torch.abs(diff_logit)

        abs_prev_logit = torch.abs(prev_logit)
        abs_curr_logit = torch.abs(curr_logit)
        conf_gap = abs_curr_logit - abs_prev_logit

        both_pos_prob = prev_prob * curr_prob
        both_neg_prob = (1.0 - prev_prob) * (1.0 - curr_prob)

        stats = torch.stack(
            [
                prev_prob,
                curr_prob,
                mean_logit,
                diff_logit,
                abs_diff_logit,
                abs_prev_logit,
                abs_curr_logit,
                conf_gap,
                both_pos_prob,
                both_neg_prob,
            ],
            dim=-1,
        )
        return stats

    def build_prev_reliability(self, prev_self_logit, prev_label_known):
        """
        Reliability of previous-derived information.

        If prev_label_known == 1, the previous true label is known positive.
        So a positive prev_self_logit should increase reliability,
        while a negative prev_self_logit should decrease reliability.

        If prev_label_known == 0, reliability is learned more softly from
        prediction confidence itself.
        """
        prev_self_prob = torch.sigmoid(prev_self_logit)
        abs_prev_self_logit = torch.abs(prev_self_logit)
        known = prev_label_known.float().view(-1)

        reliability_in = torch.stack(
            [
                prev_self_logit,
                prev_self_prob,
                abs_prev_self_logit,
                known,
            ],
            dim=-1,
        )
        h_rel = self.prev_reliability_mlp(reliability_in)
        learned_rel = torch.sigmoid(self.prev_reliability_head(h_rel)).view(-1)

        # explicit positive-known correction:
        # if known==1, push reliability upward when prev_self_logit is positive,
        # downward when prev_self_logit is negative
        positive_consistency = torch.sigmoid(prev_self_logit)  # high if predicts positive
        reliability = torch.where(
            known > 0.5,
            0.5 * learned_rel + 0.5 * positive_consistency,
            learned_rel,
        )
        return reliability.clamp(0.0, 1.0)

    def forward(self, x_prev, x_prev_self, x_curr, prev_label_known=None, return_aux=False):
        # ----- main-task branches -----
        prev_logit_raw = self.prev_model(x_prev).view(-1)       # prev -> current target
        curr_logit = self.curr_model(x_curr).view(-1)           # curr -> current target

        # ----- previous-self branch for reliability + aux pair head -----
        prev_self_logit_raw = self.prev_self_model(x_prev_self).view(-1)   # prev -> previous target

        if prev_label_known is None:
            prev_label_known = torch.zeros_like(prev_self_logit_raw)

        reliability = self.build_prev_reliability(prev_self_logit_raw, prev_label_known)

        # reliability-gated previous signals
        prev_logit = reliability * prev_logit_raw
        prev_self_logit = reliability * prev_self_logit_raw

        # ----- main head -----
        main_inputs = []
        if self.use_prev_logit:
            main_inputs.append(prev_logit.unsqueeze(-1))
        if self.use_curr_logit:
            main_inputs.append(curr_logit.unsqueeze(-1))

        main_summary_stats = None
        if self.use_summary_stats:
            main_summary_stats = self.build_main_summary_stats(prev_logit, curr_logit)
            main_inputs.append(main_summary_stats)

        prev_contrib = None
        if self.use_prev_contrib:
            prev_contrib_raw = self.prev_model.get_feature_contributions(x_prev)
            prev_contrib = reliability.unsqueeze(-1) * prev_contrib_raw
            main_inputs.append(prev_contrib)

        curr_contrib = None
        if self.use_curr_contrib:
            curr_contrib = self.curr_model.get_feature_contributions(x_curr)
            main_inputs.append(curr_contrib)

        main_inputs.append(reliability.unsqueeze(-1))

        z_main = torch.cat(main_inputs, dim=-1)
        h_main = self.main_fusion(z_main)

        raw_w = self.main_weight_head(h_main)
        weights = F.softmax(raw_w, dim=-1)
        w_prev = weights[:, 0]
        w_curr = weights[:, 1]
        base_curr_logit = w_prev * prev_logit + w_curr * curr_logit

        delta = self.main_delta_head(h_main).view(-1)
        gate = torch.sigmoid(self.main_gate_head(h_main)).view(-1)
        curr_binary_logit = base_curr_logit + gate * delta

        # ----- auxiliary pair head -----
        prev_self_prob = torch.sigmoid(prev_self_logit)
        curr_prob = torch.sigmoid(curr_logit)
        abs_prev_self_logit = torch.abs(prev_self_logit)
        abs_curr_logit = torch.abs(curr_logit)

        known = prev_label_known.float().view(-1, 1)
        known_repr = self.known_state_encoder(known)

        aux_inputs = [
            prev_self_logit.unsqueeze(-1),
            curr_logit.unsqueeze(-1),
            reliability.unsqueeze(-1),
            torch.stack(
                [prev_self_prob, curr_prob, abs_prev_self_logit, abs_curr_logit],
                dim=-1
            ),
            known_repr,
        ]

        prev_self_contrib = None
        if self.use_prev_self_contrib:
            prev_self_contrib_raw = self.prev_self_model.get_feature_contributions(x_prev_self)
            prev_self_contrib = reliability.unsqueeze(-1) * prev_self_contrib_raw
            aux_inputs.append(prev_self_contrib)

        if self.use_curr_contrib and curr_contrib is not None:
            aux_inputs.append(curr_contrib)
        elif self.use_curr_contrib:
            curr_contrib = self.curr_model.get_feature_contributions(x_curr)
            aux_inputs.append(curr_contrib)

        z_aux = torch.cat(aux_inputs, dim=-1)
        h_aux = self.aux_fusion(z_aux)
        pair_logits = self.aux_classifier(h_aux)

        if return_aux:
            return {
                "curr_binary_logit": curr_binary_logit,
                "pair_logits": pair_logits,
                "prev_logit_raw": prev_logit_raw,
                "prev_logit": prev_logit,
                "curr_logit": curr_logit,
                "prev_self_logit_raw": prev_self_logit_raw,
                "prev_self_logit": prev_self_logit,
                "prev_reliability": reliability,
                "w_prev": w_prev,
                "w_curr": w_curr,
                "base_curr_logit": base_curr_logit,
                "delta": delta,
                "gate": gate,
                "known_repr": known_repr,
                "main_summary_stats": main_summary_stats,
                "prev_contrib": prev_contrib,
                "curr_contrib": curr_contrib,
                "prev_self_contrib": prev_self_contrib,
            }

        return {
            "curr_binary_logit": curr_binary_logit,
            "pair_logits": pair_logits,
        }