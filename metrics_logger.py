
from collections import deque


class MetricsLogger:
    #default window size is 100
    def __init__(
        self,
        window_size=100,
        success_threshold=0.90,
        required_consecutive_windows=3
    ):
        #handling invalid inputs for window size, success threshold and required conseuctive windows
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size <= 0:
            raise ValueError("Window size must be a positive integer.")

        if not 0 < success_threshold <= 1:
            raise ValueError("Success threshold must be between 0 and 1.")

        if not isinstance(required_consecutive_windows, int) or isinstance(required_consecutive_windows, bool) or required_consecutive_windows <= 0:
            raise ValueError("Required consecutive windows must be a positive integer.")

        self.window_size = window_size
        self.success_threshold = success_threshold
        self.required_consecutive_windows = required_consecutive_windows

        self.episodes = []
        self.recent_episodes = deque(maxlen=window_size)

        self.consecutive_successful_windows = 0

    #logging metrics for one episode
    def log_episode(self, episode, total_reward, steps, success):

        #handling invalid inputs for episode, steps and success
        if not isinstance(episode, int) or isinstance(episode, bool) or episode <= 0:
            raise ValueError("Episode must be a positive integer.")

        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            raise ValueError("Steps must be a positive integer.")

        if not isinstance(success, bool):
            raise ValueError("Success must be a Boolean.")

        #record to be logged
        record = {
            "episode": episode,
            "total_reward": float(total_reward),
            "steps": steps,
            "success": success
        }


        #appending log to list of episodes and recent episodes
        self.episodes.append(record)
        self.recent_episodes.append(record)

    #function to calculate success rate of recent episodes
    def get_success_rate(self):

        if not self.recent_episodes:
            return 0.0

        successful = sum(
            episode["success"] for episode in self.recent_episodes
        )
        #getting ratio of successful episodes to number of recent episodes
        return successful / len(self.recent_episodes)

    def get_average_steps_per_delivery(self):

        #extracting successful episodes from recent episodes
        successful_episodes = [
            episode for episode in self.recent_episodes
            if episode["success"]
        ]

        if not successful_episodes:
            return None

        #getting total steps from successful episodes
        total_steps = sum(
            episode["steps"] for episode in successful_episodes
        )

  
        return total_steps / len(successful_episodes)


    #function to check if agent has converged
    def check_convergence(self):

        if len(self.recent_episodes) < self.window_size:
            return False

        if self.get_success_rate() >= self.success_threshold:
            self.consecutive_successful_windows += 1
        else:
            self.consecutive_successful_windows = 0

        return (
            self.consecutive_successful_windows
            >= self.required_consecutive_windows
        )
