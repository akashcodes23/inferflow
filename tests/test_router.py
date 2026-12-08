from inferflow.gateway.router import HashRing


def nodes(n):
    return {f"w{i}": f"http://w{i}" for i in range(n)}


def test_same_key_is_sticky():
    ring = HashRing(nodes(4))
    assert ring.candidates("user-42")[0] == ring.candidates("user-42")[0]


def test_empty_ring_has_no_candidates():
    assert HashRing().candidates("x") == []


def test_candidates_are_distinct_for_failover():
    ring = HashRing(nodes(3))
    picks = ring.candidates("k", count=2)
    assert len(picks) == 2 and picks[0][0] != picks[1][0]


def test_single_node_returns_one_candidate():
    assert len(HashRing(nodes(1)).candidates("k", count=2)) == 1


def test_load_is_roughly_balanced():
    ring = HashRing(nodes(4))
    counts = {}
    for i in range(8000):
        w = ring.candidates(f"key-{i}")[0][0]
        counts[w] = counts.get(w, 0) + 1
    assert all(1200 < c < 2800 for c in counts.values()), counts  # ideal is 2000 each


def test_removing_a_node_only_remaps_its_own_keys():
    ring = HashRing(nodes(4))
    keys = [f"key-{i}" for i in range(4000)]
    before = {k: ring.candidates(k)[0][0] for k in keys}
    ring.update(nodes(3))  # w3 removed
    moved = [k for k in keys if before[k] != ring.candidates(k)[0][0]]
    assert all(before[k] == "w3" for k in moved)  # nothing else was disturbed
    assert len(moved) < 0.40 * len(keys)


def test_p2c_picks_less_loaded_worker_and_distinct_failover():
    ring = HashRing(nodes(3))
    assert HashRing().p2c_candidates({}) == []
    assert len(HashRing(nodes(1)).p2c_candidates({})) == 1

    in_flight = {"w0": 10, "w1": 10, "w2": 0}
    w2_first = 0
    for _ in range(50):
        picks = ring.p2c_candidates(in_flight)
        assert len(picks) == 2 and picks[0][0] != picks[1][0]
        if picks[0][0] == "w2":
            w2_first += 1
    assert w2_first > 20  # whenever w2 is sampled, it must win over w0/w1
