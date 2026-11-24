"""
Curriculum training strategy (Required Technique 1).

Big idea: don't throw the robot into the hardest warehouse on day one.
It starts on Stage 1 (one fixed package, empty floor) and moves up a stage only
once it reliably delivers on the current one:

    Stage 1  fixed package, no walls
    Stage 2  + three fixed walls
    Stage 3  + random package and delivery spots every episode
    Stage 4  + two moving obstacles
    Stage 5  + battery limit and a charging pad

All five stages share the same 212-value observation and 4 actions, so one
network and one replay buffer are carried through the whole curriculum.
"""

from metrics_logger import MetricsLogger


class Curriculum:
    """Decides which stage to train on and when to move up.

    Promotion rule: once at least `min_episodes` have been played on a stage,
    move up when the delivery rate over the last `window` episodes reaches
    `threshold`. If a stage takes longer than `max_episodes`, move up anyway
    (and record it), so one stubborn stage can't eat the whole budget.
    """

    def __init__(self, stages=(1, 2, 3, 4, 5), window=100, threshold=0.9,
                 min_episodes=100, max_episodes=1500):
        stages = tuple(stages)
        if not stages:
            raise ValueError("[FAIL] The curriculum needs at least one stage.")
        if window <= 0 or min_episodes <= 0 or max_episodes <= 0:
            raise ValueError("[FAIL] window, min_episodes and max_episodes must be positive.")
        if min_episodes > max_episodes:
            raise ValueError("[FAIL] min_episodes cannot be larger than max_episodes.")
        if min_episodes < window:
            # Otherwise a stage could be passed on a half-empty window.
            raise ValueError("[FAIL] min_episodes must be at least the window size.")
        if not 0 < threshold <= 1:
            raise ValueError("[FAIL] threshold must be between 0 and 1.")

        self.stages = stages
        self.window = window
        self.threshold = threshold
        self.min_episodes = min_episodes
        self.max_episodes = max_episodes

        self.index = 0
        self.history = []  # one record per finished stage, for the report
        self._new_stage()

    def _new_stage(self):
        # A fresh logger per stage, so Stage 1 successes don't count toward Stage 2.
        self.logger = MetricsLogger(window_size=self.window,
                                    success_threshold=self.threshold)
        self.episodes_on_stage = 0

    @property
    def stage(self):
        return self.stages[self.index]

    @property
    def is_final_stage(self):
        return self.index == len(self.stages) - 1

    def success_rate(self):
        return self.logger.get_success_rate()

    def record(self, total_reward, steps, success, global_episode):
        """Log one finished episode. Returns the reason for a promotion
        ("mastered" or "budget"), or None if the robot stays on this stage."""
        self.episodes_on_stage += 1
        self.logger.log_episode(self.episodes_on_stage, total_reward, max(int(steps), 1), bool(success))

        if self.is_final_stage or self.episodes_on_stage < self.min_episodes:
            return None

        if self.success_rate() >= self.threshold:
            reason = "mastered"
        elif self.episodes_on_stage >= self.max_episodes:
            reason = "budget"
        else:
            return None

        self.history.append({
            "stage": self.stage,
            "episodes": self.episodes_on_stage,
            "ended_at_episode": global_episode,
            "success_rate": round(self.success_rate(), 3),
            "reason": reason,
        })
        self.index += 1
        self._new_stage()
        return reason
