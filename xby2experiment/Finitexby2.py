from typing import List, Tuple, Set

class FiniteDynamicalSystem:
    """
    Finite deterministic/non-deterministic system for opacity checking.
    """

    def __init__(self):
        # Transition map
        self.transitions = {
            5.0:  [2.0, 3.0],
            2.0:  [1.0],
            3.0:  [1.5],
            1.0:  [0.5],
            1.5: [0.75],
            0.5: [0.5],    # self-loop
            0.75:[0.75],  # self-loop
            6.0:  [3.0, 4.0],
            4.0:  [2.0]
        }
        self.secret_initial     = [5.0]
        self.non_secret_initial = [6.0]

    def f(self, x: float) -> List[float]:
        """Return all possible successors of state x."""
        return self.transitions.get(x, [])

    def _unroll_reachable(self, initials: List[float]) -> Set[float]:
        """
        Compute all states reachable from `initials` via any number of transitions.
        """
        visited  = set(initials)
        frontier = list(initials)
        while frontier:
            next_frontier = []
            for x in frontier:
                for nxt in self.f(x):
                    if nxt not in visited:
                        visited.add(nxt)
                        next_frontier.append(nxt)
            frontier = next_frontier
        return visited

    def get_all_valid_pairs(self) -> List[Tuple[float,float]]:
        """
        Return all valid (x1, x3) pairs where:
          - x1 is reachable from the secret initial state
          - x3 is reachable from x1 via one or more transitions
        """
        reachable_x1 = self._unroll_reachable(self.secret_initial)
        pairs = []
        for x1 in reachable_x1:
            reachable_x3 = self._unroll_reachable([x1])
            for x3 in reachable_x3:
                if x3 != x1:  # exclude trivial self-pair
                    pairs.append((x1, x3))
        return sorted(pairs)

    def get_all_valid_triples(self) -> List[Tuple[float,float,float]]:
        """
        Return all valid (x1, x2, x3) triples with synchronous evolution.
        """
        reachable_x3s = self._unroll_reachable(self.secret_initial)
        init_triples = [(5.0, 6.0, x3) for x3 in reachable_x3s]
        visited = set(init_triples)
        frontier = list(init_triples)
        while frontier:
            x1, x2, x3 = frontier.pop()
            for x1p in self.f(x1):
                for x2p in self.f(x2):
                    t = (x1p, x2p, x3)
                    if x3 <= x1p:
                        if t not in visited:
                            visited.add(t)
                            frontier.append(t)
        return sorted(visited)

    def is_opaque_pair(self, x1: float, x2: float, delta: float = 1.0) -> bool:
        """
        Return True if |x1 - x2| <= delta (NOT opaque), else False.
        """
        return abs(x1 - x2) <= delta
    
    def get_non_secret_initials(self):
        return self.non_secret_initial


if __name__ == "__main__":
    sys = FiniteDynamicalSystem()
    pairs = sys.get_all_valid_pairs()
    print("Valid (x1, x3) pairs:")
    for p in pairs:
        print(" ", p)
    triples = sys.get_all_valid_triples()
    print("Valid (x1, x2, x3) triples:")
    for t in triples:
        print(" ", t)      