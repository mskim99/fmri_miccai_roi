"""Balanced sampling of subject and training-object indices for shared V4."""

from random import Random


class BalancedSampler:
    """Shuffle subjects once per round and cover each subject's objects once per epoch.

    An epoch has n_objects rounds. Each round visits each subject exactly once,
    so even an incomplete round leaves cumulative subject counts within one.
    Each epoch has its own local RNG, making the cursor sufficient for resume.
    """

    def __init__(self, n_subjects: int, n_objects: int, seed: int):
        if any(type(n) is not int or n < 1 for n in (n_subjects, n_objects)):
            raise ValueError("V4 sampling needs positive integer subject and object counts.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("V4 sampling needs an integer seed in [0, 2**32).")
        self.n_subjects = n_subjects
        self.n_objects = n_objects
        self.seed = seed
        self.drawn = 0
        self._epoch = None
        self._pairs = []

    def _shuffle_epoch(self, epoch):
        rng = Random((epoch << 32) | self.seed)
        subjects = list(range(self.n_subjects))
        orders = [list(range(self.n_objects)) for _ in subjects]
        for order in orders:
            rng.shuffle(order)
        pairs = []
        for index in range(self.n_objects):
            rng.shuffle(subjects)
            pairs.extend((s, orders[s][index]) for s in subjects)
        self._pairs = pairs
        self._epoch = epoch

    def draw(self, count: int) -> list[tuple[int, int]]:
        """Return the next count pairs, carrying unused samples into the next batch."""
        if type(count) is not int or count < 1:
            raise ValueError("V4 draw count must be a positive integer.")
        size = self.n_subjects * self.n_objects
        batch = []
        while len(batch) < count:
            epoch, offset = divmod(self.drawn, size)
            if self._epoch != epoch:
                self._shuffle_epoch(epoch)
            take = min(count - len(batch), size - offset)
            batch.extend(self._pairs[offset : offset + take])
            self.drawn += take
        return batch

    def state_dict(self):
        return {
            "version": 1,
            "n_subjects": self.n_subjects,
            "n_objects": self.n_objects,
            "seed": self.seed,
            "drawn": self.drawn,
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        if (
            not isinstance(state, dict)
            or state.keys() != expected.keys()
            or any(type(value) is not int for value in state.values())
            or state["drawn"] < 0
            or any(state[key] != expected[key] for key in expected if key != "drawn")
        ):
            raise ValueError("Invalid or incompatible V4 sampler state.")
        self.drawn = state["drawn"]
