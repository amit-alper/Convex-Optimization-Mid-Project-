"""Measure optimizer callbacks without changing the solver's objective or deadlines."""

from time import perf_counter_ns, thread_time_ns


class EvaluationProbe:
    def __init__(self, *, maxiter=None, save_scores=False):
        self.maxiter = maxiter
        self.save_scores = save_scores
        self.attempted = self.completed = self.iterations = self.wall_ns = self.cpu_ns = 0
        self.status = "skipped"
        self.scores = []

    def wrap(self, minimize):
        def measure(function, initial, *, callback=None, options=None, **kwargs):
            def evaluate(vector):
                self.attempted += 1
                cpu = thread_time_ns()
                started = perf_counter_ns()
                try:
                    result = function(vector)
                finally:
                    self.wall_ns += perf_counter_ns() - started
                    self.cpu_ns += thread_time_ns() - cpu
                self.completed += 1
                if self.save_scores:
                    self.scores.append(result[0])
                return result

            def progress(vector):
                self.iterations += 1
                if callback is not None:
                    return callback(vector)

            if self.maxiter is not None:
                options = {**options, "maxiter": self.maxiter}
            try:
                result = minimize(evaluate, initial, callback=progress, options=options, **kwargs)
            except Exception as error:
                name = type(error).__name__
                self.status = "deadline" if name in ("_DeadlineReached", "DeadlineReached") else name
                raise
            self.status = str(result.message)
            return result
        return measure

    def fields(self):
        return dict(iterations=self.iterations, evaluations_attempted=self.attempted,
                    evaluations_completed=self.completed, evaluation_wall_s=self.wall_ns * 1e-9,
                    evaluation_cpu_s=self.cpu_ns * 1e-9, stop=self.status)
