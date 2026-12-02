"""T12 / T13: observation contract and actor isolation from privileged critic inputs."""
import torch

from .conftest import requires_gpu, run_check


def test_actor_output_independent_of_critic_inputs():
    from parttwin1d.rl.networks import AsymmetricAgent

    torch.manual_seed(0)
    ag = AsymmetricAgent(35).eval()
    ao = {"rgb": torch.randint(0, 256, (5, 84, 84, 9), dtype=torch.uint8), "proprio": torch.randn(5, 22)}
    m1 = ag.actor_mean(ao, torch.randn(5, 35))
    m2 = ag.actor_mean(ao, torch.randn(5, 35) * 100)
    assert torch.equal(m1, m2)
    # changing critic parameters (and running the critic) never changes the actor
    with torch.no_grad():
        for p in ag.critic.parameters():
            p.add_(torch.randn_like(p))
    assert torch.equal(ag.actor_mean(ao, None), m1)
    assert not set(map(id, ag.actor.parameters())) & set(map(id, ag.critic.parameters()))


def test_actor_has_no_privileged_inputs():
    import inspect

    from parttwin1d.rl import observations as O
    from parttwin1d.rl.networks import VisualActor

    assert list(inspect.signature(VisualActor.forward).parameters) == ["self", "rgb", "proprio"]
    privileged = {"door_e", "door_q_norm", "door_qd", "log_J_ratio", "log_c_ratio", "patch_dist", "tool_door_force_peak"}
    assert not privileged & set(O.PROPRIO_FIELDS)
    assert O.PROPRIO_DIM == 22 and O.CRITIC_FIELDS[:22] == O.PROPRIO_FIELDS


@requires_gpu
def test_observation_contract():
    r = run_check("obs")
    assert r["actor_keys"] == ["proprio", "rgb"]
    assert r["rgb_shape"] == [3, 84, 84, 9] and r["rgb_dtype"] == "torch.uint8"
    assert r["proprio_shape"] == [3, 22] and r["critic_shape"] == [3, r["critic_dim"]]
    assert r["finite"] and r["chronological"] and r["frames_change"]
    assert 0 <= r["rgb_range"][0] <= r["rgb_range"][1] <= 255
