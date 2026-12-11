"""Team credit for the episode-native PrimeRL score-centering runtime."""
import math

from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.routing import assign_advantages


class NativeTeamPrimeGRPOAlgorithm(Algorithm):
    """Shared reward minus the mean across complete attempts, without std scaling."""

    requires_complete_group = True

    def __init__(self, config, clients):
        super().__init__(config, clients)
        self.team_attempts = config.team_attempts
        self.per_agent_rewards = config.per_agent_rewards

    async def score_group(self, episodes):
        if len(episodes) != self.team_attempts:
            raise ValueError('Group credit requires every attempt')
        teams = [list(episode.traces) for episode in episodes]
        if any(not team or any(t.has_error for t in team) for team in teams):
            raise ValueError('Group credit requires clean nonempty attempts')
        if len({t.task.data.idx for team in teams for t in team}) != 1:
            raise ValueError('Group credit cannot mix questions')
        rewards = []
        for team in teams:
            values = {t.reward for t in team}
            if (not self.per_agent_rewards and len(values) != 1) or not all(math.isfinite(v) for v in values):
                raise ValueError('All agents must have the same finite shared reward')
            rewards.append(sum(t.reward for t in team) / len(team))
        mean = sum(rewards) / len(rewards)
        for team, reward in zip(teams, rewards):
            for trace in team:
                assign_advantages(trace, (trace.reward if self.per_agent_rewards else reward) - mean)
