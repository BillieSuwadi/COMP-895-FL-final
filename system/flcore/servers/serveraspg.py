"""Participation-gap-aware FedAS server."""

import copy

from flcore.servers.pg_aggregation import (
    ParticipationTracker,
    participation_gap_weights,
)
from flcore.servers.serveras import FedAS


class FedASPG(FedAS):
    """FedAS with t-FIM scores discounted by participation gap."""

    def __init__(self, args, times):
        super().__init__(args, times)
        self.pg_lambda = args.pg_lambda
        self.participation_tracker = ParticipationTracker(
            client.id for client in self.clients
        )
        self.last_aggregation_diagnostics = []

    def aggregate_wrt_fisher(self):
        assert len(self.uploaded_models) > 0

        fim_values = [
            self.clients[client_id].fim_trace_history[-1]
            for client_id in self.uploaded_ids
        ]
        gap_by_id = self.participation_tracker.gaps(
            self.uploaded_ids, self.current_round
        )
        gaps = [gap_by_id[client_id] for client_id in self.uploaded_ids]
        result = participation_gap_weights(
            fim_values,
            gaps,
            self.pg_lambda,
            fallback_weights=self.uploaded_weights,
        )

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for parameter in self.global_model.parameters():
            parameter.data.zero_()
        for weight, client_model in zip(result.weights, self.uploaded_models):
            self.add_parameters(weight, client_model)

        self.last_aggregation_diagnostics = [
            {
                "round": self.current_round,
                "client_id": client_id,
                "fim": raw_fim,
                "participation_gap": gap,
                "adjusted_score": adjusted_score,
                "aggregation_weight": weight,
                "pg_lambda": self.pg_lambda,
                "fallback_reason": result.fallback_reason,
            }
            for client_id, raw_fim, gap, adjusted_score, weight in zip(
                self.uploaded_ids,
                result.raw_fim,
                result.gaps,
                result.adjusted_scores,
                result.weights,
            )
        ]
        self.participation_tracker.mark_participated(
            self.uploaded_ids, self.current_round
        )
