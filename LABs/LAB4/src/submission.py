"""Example API only: replace idle actions with the team's learned policy.

Bundle as submission.py at ZIP root, together with model weights and required
Python modules. Training is separate; the evaluator only calls inference.
"""
class Agent:
    def __init__(self,artifact_dir):
        self.artifact_dir=artifact_dir
        # Load your frozen parameters here. torch.load(..., weights_only=True)
        # or np.load(..., allow_pickle=False) are suitable for tensor weights.

    def reset(self,episode_seeds,role):
        self.role=role
        # Initialize separate recurrent state / RNG for every batch element.

    def act_batch(self,observations):
        # Each element is an independent episode at the same timestep.
        return [4 for _ in observations]
