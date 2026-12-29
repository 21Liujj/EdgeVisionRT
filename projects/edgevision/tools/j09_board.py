"""Single-owner, synchronous visual workloads. One registered map for every RGB-D profile."""
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns as now

from j12_map import Surface

# Period in input frames. Depth and detection have priority even under backlog.
PROFILES = {
    'workcell': dict(detect=1, depth=1, segment=12),
    'mobile': dict(detect=1, depth=1, ego=2, dock=3),
    'human': dict(depth=1, pose=3, hand=3),
    'mixed': dict(detect=1, depth=1, ego=2, dock=3, pose=6, hand=6, segment=12),
    'object_depth': dict(detect=1, depth=1),
}
SPECIAL = {'pose', 'hand', 'segment'}


class Scheduler:
    """User-selected periodic requests. No carried-over image or result, just pending work."""
    def __init__(self, periods, policy, hz, estimates):
        if policy not in ('burst', 'spread', 'depth_first', 'balanced') or not 1 <= hz <= 120:
            raise ValueError('BAD_POLICY')
        if policy == 'depth_first' and 'relative' not in periods:
            raise ValueError('NEEDS_RELATIVE')
        if policy == 'balanced' and periods != dict(PROFILES['mixed'], relative=6):
            raise ValueError('NEEDS_MIXED_RELATIVE')
        if not periods or any(type(p) is not int or p < 1 for p in periods.values()):
            raise ValueError('BAD_PERIOD')
        self.periods = dict(periods)
        self.policy = policy
        self.hz = hz
        self.cost = dict(estimates)
        self.pending = {}
        self.seq = -1

    def tick(self, i):
        return i*1000000000//self.hz

    def issue(self, i):
        if i != self.seq+1:
            raise ValueError('BAD_SEQUENCE')
        self.seq = i
        for task, every in self.periods.items():
            if i % every == 0:
                if task in self.pending:
                    raise RuntimeError('REQUEST_NOT_ACCOUNTED')
                self.pending[task] = i

    def take(self, elapsed):
        # Force service on the final tick. Do not silently drop slow tasks.
        def key(t):
            # On simultaneous releases only, try the 5 Hz group before a fresh dock.
            # Alternate which human task goes first on both segmentation phases.
            # Only the ordering changes. Admission and real deadlines below still apply.
            if (self.policy == 'balanced' and self.seq % 6 == 0 and self.pending[t] == self.seq
                    and t in ('dock', 'relative', 'pose', 'hand')):
                pose_first = (self.seq//6) % 4 in (0, 3)
                human = ('pose', 'hand') if pose_first else ('hand', 'pose')
                return (self.seq+6, 6, ('relative', *human, 'dock').index(t), 0)
            # depth_first only breaks equal deadline/period ties.
            prefer = self.policy == 'depth_first' and t == 'relative'
            return (self.pending[t]+self.periods[t], self.periods[t], not prefer, -self.cost[t])
        order = list(self.pending)
        if self.policy != 'burst':
            order.sort(key=lambda t: (self.periods[t] != 1,
                                      key(t) if self.periods[t] != 1 else (0, 0, 0)))
        for t in order:
            release = self.pending[t]
            end = release+self.periods[t]
            slack = self.tick(self.seq+1)-elapsed
            # Admit an indivisible large job in a clear slot if its normal
            # cost exceeds the remaining budget of even an otherwise idle tick.
            primary = sum(self.cost[k] for k, v in self.periods.items() if v == 1)
            fresh = elapsed-self.tick(self.seq) <= primary+2000000
            if (self.policy == 'burst' or end == self.seq+1
                    or self.cost[t]+1000000 <= slack
                    or (fresh and self.cost[t]+primary > self.tick(1))):
                self.pending.pop(t)
                return t, release, self.tick(end)
        return None

    def record(self, task, duration):
        self.cost[task] = (3*self.cost[task]+duration)//4


class Board:
    """Caller owns frame buffers until step returns. Reset on source changes."""
    def __init__(self, profile, detect=None, specialist=None, mono=None, relative_period=6):
        self.periods = dict(PROFILES[profile])
        self.mono = mono
        if mono is not None:
            if type(relative_period) is not int or relative_period < 1:
                raise ValueError('BAD_RELATIVE_PERIOD')
            self.periods['relative'] = relative_period
        self.detect, self.specialist = detect, specialist
        self.reset()

    def reset(self):
        self.surface = Surface()
        if 'ego' in self.periods:
            from j09_ego import Ego
            self.ego = Ego()
        if 'dock' in self.periods:
            from j09_dock import Dock
            self.dock = Dock()
        if self.specialist is not None:
            self.specialist.reset()

    def run_task(self, task, bgr, i, pair, results):
        if task == 'detect':
            return self.detect(bgr)
        if task == 'depth':
            return self.surface.step(i, bgr.shape[:2], pair, results.get('detect', ()))
        if task == 'relative':
            # Do not conceal a corrupt paired sample, or mix scales in one field.
            if pair is not None:
                return dict(frame_id=i, valid=False, kind='relative_inverse',
                            relative_inv=None, reason='PAIRED_INPUT')
            return self.mono.step(bgr, i)
        if task in SPECIAL:
            return self.specialist.step(task, bgr, i)
        if task in ('ego', 'dock'):
            return getattr(self, task).step(bgr, i)
        raise ValueError('UNKNOWN_TASK')

    def step(self, scheduler, bgr, i, origin, pair=None, publish=None):
        """Publish (source frame, task, output) immediately, before slower work.

        The optional synchronous callback is included in each measured cost.
        A caller waiting for the aggregate return will see the last task's latency.
        """
        if scheduler.periods != self.periods:
            raise ValueError('PROFILE_CHANGED')
        scheduler.issue(i)
        results, trace = {}, []
        while True:
            request = scheduler.take(now()-origin)
            if request is None:
                break
            task, release, deadline = request
            begin = now()
            row = self.run_task(task, bgr, i, pair, results)
            if publish is not None:
                publish(i, task, row)
            end = now()
            results[task] = row
            scheduler.record(task, end-begin)
            if task == 'depth':
                count = row['valid_pixels']
            elif task == 'detect':
                count = len(row)
            elif task in SPECIAL:
                count = row['count']
            else:
                count = int(row['valid'])
            trace.append((task, release, i, begin-origin, end-origin, deadline, count))
        return results, trace


@contextmanager
def board(profile, engine, lib, paths, mono_path=None, relative_period=6):
    with ExitStack() as stack:
        tasks = PROFILES[profile]
        detect, specialist = None, None
        if 'detect' in tasks:
            from j01_ptq_eval import predict
            from j09_candidates import load as load_candidates
            from j09_pack import load as load_pack
            pack, decode = load_pack(lib), load_candidates(lib)
            infer = stack.enter_context(predict(engine))

            def detect(bgr):
                x, geom = pack(bgr)
                return decode(infer(x), geom)

        if SPECIAL.intersection(tasks):
            from j09_specialists import Specialist
            need = set(tasks).intersection({'pose', 'segment'})
            if 'hand' in tasks:
                need.update(('det', 'kpt'))
            specialist = stack.enter_context(Specialist({k: paths[k] for k in need}))
        mono = None
        if mono_path is not None:
            from j12_mono import Relative, load
            predictor = None

            def infer_relative(tensor):
                nonlocal predictor
                if predictor is None:
                    predictor = load(mono_path)
                return predictor(tensor)

            mono = Relative(infer_relative)
        yield Board(profile, detect, specialist, mono, relative_period)
