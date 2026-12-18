import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, units, input_size):
        super(MLP, self).__init__()
        layers = []
        for output_size in units:
            layers.append(nn.Linear(input_size, output_size))
            layers.append(nn.ELU())
            input_size = output_size
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


def upgrade_legacy_critic(sd):
    """Remap pre-multi-critic ckpts (one `value` head on the shared actor trunk) onto critic_mlps/value_heads."""
    if "value.weight" not in sd:
        return sd
    sd = dict(sd)
    weight, bias = sd.pop("value.weight"), sd.pop("value.bias")
    trunk = {k[len("actor_mlp.") :]: v for k, v in sd.items() if k.startswith("actor_mlp.")}
    # legacy value = value(actor_mlp(obs)), so an actor-trunk copy per head reproduces it exactly
    for r in range(weight.shape[0]):
        for k, v in trunk.items():
            sd[f"critic_mlps.{r}.{k}"] = v.clone()
        sd[f"value_heads.{r}.weight"] = weight[r : r + 1].clone()
        sd[f"value_heads.{r}.bias"] = bias[r : r + 1].clone()
    return sd


class ActorCritic(nn.Module):
    def __init__(self, kwargs):
        nn.Module.__init__(self)
        actions_num = kwargs.pop("actions_num")
        input_shape = kwargs.pop("input_shape")
        self.units = kwargs.pop("actor_units")
        num_rewards = kwargs.pop("num_rewards", 1)
        self.critic_units = kwargs.pop("critic_units", None) or self.units
        mlp_input_shape = input_shape[0]

        out_size = self.units[-1]

        self.actor_mlp = MLP(units=self.units, input_size=mlp_input_shape)
        # one independent critic (trunk + scalar head) per reward -> value (B, num_rewards)
        self.critic_mlps = nn.ModuleList(
            [MLP(units=self.critic_units, input_size=mlp_input_shape) for _ in range(num_rewards)]
        )
        self.value_heads = nn.ModuleList([nn.Linear(self.critic_units[-1], 1) for _ in range(num_rewards)])
        self.mu = torch.nn.Linear(out_size, actions_num)
        self.sigma = nn.Parameter(torch.zeros(actions_num, requires_grad=True, dtype=torch.float32), requires_grad=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                fan_out = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
                if getattr(m, "bias", None) is not None:
                    torch.nn.init.zeros_(m.bias)
            if isinstance(m, nn.Linear):
                if getattr(m, "bias", None) is not None:
                    torch.nn.init.zeros_(m.bias)
        nn.init.constant_(self.sigma, 0)

    @torch.no_grad()
    def act(self, obs_dict):
        # used specifically to collection samples during training
        # it contains exploration so needs to sample from distribution
        mu, logstd, value = self._actor_critic(obs_dict)
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        selected_action = distr.sample()
        result = {
            "neglogpacs": -distr.log_prob(selected_action).sum(1),
            "values": value,
            "actions": selected_action,
            "mus": mu,
            "sigmas": sigma,
        }
        return result

    @torch.no_grad()
    def act_inference(self, obs_dict):
        # used for testing
        mu, logstd, value = self._actor_critic(obs_dict)
        return mu, value

    def _actor_critic(self, obs_dict):
        obs = obs_dict["obs"]
        x = self.actor_mlp(obs)
        value = torch.cat([head(trunk(obs)) for trunk, head in zip(self.critic_mlps, self.value_heads)], dim=-1)
        mu = self.mu(x)
        sigma = self.sigma
        return mu, mu * 0 + sigma, value

    def forward(self, input_dict):
        prev_actions = input_dict.get("prev_actions", None)
        mu, logstd, value = self._actor_critic(input_dict)
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        entropy = distr.entropy().sum(dim=-1)
        prev_neglogp = -distr.log_prob(prev_actions).sum(1)
        result = {
            "prev_neglogp": torch.squeeze(prev_neglogp),
            "values": value,
            "entropy": entropy,
            "mus": mu,
            "sigmas": sigma,
        }
        return result
