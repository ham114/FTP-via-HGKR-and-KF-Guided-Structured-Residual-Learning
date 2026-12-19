"""Metre-coordinate forecasting; optional controlled architecture ablations."""
import math
import torch
from torch import nn


class KalmanBaseline(nn.Module):
    """Independent axis CV filters with continuous white-acceleration Q and Joseph P."""
    def __init__(self, dt, horizon, q=(1., 1., .1), r=(100., 100., 25.),
                 initial_velocity_variance=10000., reanchor=True, speed_threshold=.5):
        super().__init__()
        if dt <= 0 or horizon < 1 or min(q) < 0 or min(r) <= 0 or initial_velocity_variance <= 0:
            raise ValueError('Invalid Kalman physical parameters')
        self.dt, self.horizon = dt, horizon
        self.reanchor, self.speed_threshold = reanchor, speed_threshold
        self.register_buffer('transition', torch.tensor([[1., dt], [0., 1.]], dtype=torch.float64))
        self.register_buffer('process', torch.tensor(q, dtype=torch.float64)[:, None, None] *
                             torch.tensor([[dt**3/3, dt**2/2], [dt**2/2, dt]], dtype=torch.float64))
        self.register_buffer('measurement', torch.tensor(r, dtype=torch.float64))
        self.initial_velocity_variance = initial_velocity_variance

    @torch.no_grad()
    def forward(self, positions):
        if positions.ndim != 3 or positions.shape[1] < 2 or positions.shape[-1] != 3:
            raise ValueError('Expected [B,T>=2,3] positions')
        if not torch.isfinite(positions).all():
            raise ValueError('NASA cache requires finite observed positions')
        p = positions.double()
        # Zero-velocity prior does not consume a measurement twice.
        state = torch.stack((p[:, 0], torch.zeros_like(p[:, 0])), -1)
        covariance = torch.diag_embed(torch.stack((self.measurement,
                         torch.full_like(self.measurement, self.initial_velocity_variance)), -1))
        covariance = covariance.expand(p.shape[0], -1, -1, -1).clone()
        eye = torch.eye(2, device=p.device, dtype=p.dtype)
        for observed in p[:, 1:].unbind(1):
            state = state @ self.transition.T
            covariance = self.transition @ covariance @ self.transition.T + self.process
            # Each axis has a scalar observation: scalar division is the linear solve.
            gain = covariance[..., :, 0] / (covariance[..., 0, 0] + self.measurement)[..., None]
            state = state + gain * (observed - state[..., 0])[..., None]
            correction = eye.expand_as(covariance).clone()
            correction[..., :, 0] -= gain
            covariance = correction @ covariance @ correction.transpose(-1, -2) + \
                         gain[..., :, None] * gain[..., None, :] * self.measurement[None, :, None, None]
        velocity = state[..., 1]
        horizontal = velocity[:, :2]
        # Last valid observed displacement supplies the low-speed fallback direction.
        fallback = torch.zeros_like(horizontal); fallback[:, 0] = 1
        for delta in (p[:, 1:, :2] - p[:, :-1, :2]).unbind(1):
            norm = delta.norm(dim=-1, keepdim=True)
            fallback = torch.where(norm > self.speed_threshold * self.dt, delta / norm.clamp_min(1e-12), fallback)
        speed = horizontal.norm(dim=-1, keepdim=True)
        direction = torch.where(speed > self.speed_threshold, horizontal / speed.clamp_min(1e-12), fallback)
        u = torch.cat((direction, torch.zeros_like(direction[:, :1])), -1)
        w = torch.stack((-u[:, 1], u[:, 0], u[:, 2]), -1)
        z = torch.zeros_like(u); z[:, 2] = 1
        rotation = torch.stack((u, w, z), -1)
        tau = torch.arange(1, self.horizon+1, device=p.device, dtype=p.dtype) * self.dt
        anchor = p[:, -1] if self.reanchor else state[..., 0]
        baseline = anchor[:, None] + tau[None, :, None] * velocity[:, None]
        return {'baseline_enu': baseline.to(positions.dtype), 'rotation': rotation.to(positions.dtype),
                'kf_state': state, 'kf_covariance': covariance}


class IntegratedBasisDecoder(nn.Module):
    def __init__(self, horizon, k, dt, scale, order=2, initial_velocity=False):
        super().__init__()
        if not 1 <= k <= horizon or order not in (0, 1, 2) or dt <= 0:
            raise ValueError('Invalid integrated basis')
        self.initial_velocity, self.horizon, self.dt = initial_velocity, horizon, dt
        j = torch.arange(horizon, dtype=torch.float64)
        psi = torch.cos(math.pi * (j[:, None]+.5)/horizon * torch.arange(k, dtype=torch.float64))
        lag = j[:, None] - j[None, :]
        g = (torch.eye(horizon, dtype=torch.float64) if order == 0 else
             torch.where(lag >= 0, dt**2*(lag+.5) if order == 2 else torch.full_like(lag, dt), 0.))
        raw = g @ psi
        norms = raw.abs().amax(0).clamp_min(1e-12)
        for name, tensor in [('psi', psi), ('integration', g), ('response_norm', norms),
                             ('phi', raw/norms), ('scale', torch.tensor(scale, dtype=torch.float64)),
                             ('tau', (j+1)*dt)]:
            self.register_buffer(name, tensor.float())
        if self.scale.shape != (3,) or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError('Residual scale must contain three positive values')

    def forward(self, coefficients, initial_velocity=None):
        residual = (self.phi @ coefficients) * self.scale
        if self.initial_velocity:
            residual = residual + self.tau[None, :, None] * initial_velocity[:, None] * self.scale / (self.horizon*self.dt)
        return residual


class DirectResidualDecoder(nn.Module):
    """H independent scaled position residuals, with no temporal basis/integration."""
    def __init__(self, horizon, dt, scale):
        super().__init__()
        self.horizon, self.dt = horizon, dt
        self.register_buffer('scale', torch.tensor(scale, dtype=torch.float32))
        if self.scale.shape != (3,) or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError('Residual scale must contain three positive values')

    def forward(self, coefficients, initial_velocity=None):
        return coefficients * self.scale


def reference_options(config):
    c = config['model']
    options = {'baseline': c.get('baseline', 'kf'), 'alignment': c.get('alignment', 'motion')}
    if options['baseline'] not in ('kf', 'cv') or options['alignment'] not in ('motion', 'global'):
        raise ValueError('Unknown reference baseline/alignment')
    return options


@torch.no_grad()
def reference_trajectory(positions, kalman, baseline='kf', alignment='motion'):
    """Apply the same reference/frame intervention in statistics and inference."""
    if baseline == 'kf':
        result = kalman(positions)
    elif baseline == 'cv':
        if positions.ndim != 3 or positions.shape[1] < 2 or positions.shape[-1] != 3:
            raise ValueError('Expected [B,T>=2,3] positions')
        if not torch.isfinite(positions).all(): raise ValueError('Nonfinite observed positions')
        p = positions.double(); velocity = (p[:, -1]-p[:, -2])/kalman.dt
        horizontal = velocity[:, :2]; fallback = torch.zeros_like(horizontal); fallback[:, 0] = 1
        for delta in (p[:, 1:, :2]-p[:, :-1, :2]).unbind(1):
            norm = delta.norm(dim=-1, keepdim=True)
            fallback = torch.where(norm > kalman.speed_threshold*kalman.dt, delta/norm.clamp_min(1e-12), fallback)
        speed = horizontal.norm(dim=-1, keepdim=True)
        direction = torch.where(speed > kalman.speed_threshold, horizontal/speed.clamp_min(1e-12), fallback)
        u = torch.cat((direction, torch.zeros_like(direction[:, :1])), -1)
        w = torch.stack((-u[:, 1], u[:, 0], u[:, 2]), -1)
        z = torch.zeros_like(u); z[:, 2] = 1
        tau = torch.arange(1, kalman.horizon+1, device=p.device, dtype=p.dtype)*kalman.dt
        result = {'baseline_enu': (p[:, -1:]+tau[None, :, None]*velocity[:, None]).to(positions.dtype),
                  'rotation': torch.stack((u, w, z), -1).to(positions.dtype),
                  'reference_velocity': velocity.to(positions.dtype)}
    else: raise ValueError('Unknown reference baseline')
    if alignment == 'global':
        result['rotation'] = torch.eye(3, device=positions.device, dtype=positions.dtype).expand(len(positions), -1, -1)
    elif alignment != 'motion': raise ValueError('Unknown reference alignment')
    return result


class TemporalEmbedding(nn.Module):
    def __init__(self, inputs, outputs, kind):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 3, padding=1) if kind == 'conv' else nn.Conv1d(inputs, outputs, 1)
        self.norm = nn.LayerNorm(outputs)
        self.extra = nn.ModuleList([nn.Conv1d(outputs, outputs, 3, padding=d, dilation=d) for d in (1, 2)]) if kind == 'tcn' else None
        self.extra_norms = nn.ModuleList([nn.LayerNorm(outputs) for _ in (1, 2)]) if kind == 'tcn' else None

    def forward(self, x):
        x = self.norm(torch.nn.functional.gelu(self.conv(x.transpose(1, 2)).transpose(1, 2)))
        if self.extra is not None:
            for conv, norm in zip(self.extra, self.extra_norms):
                x = norm(x + torch.nn.functional.gelu(conv(x.transpose(1, 2)).transpose(1, 2)))
        return x


class MixerBlock(nn.Module):
    def __init__(self, d, t, kind, dilation, dropout, feedforward=None, time_hidden=48):
        super().__init__()
        self.kind = kind
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.time = (nn.Conv1d(d, d, 5, padding=2*dilation, dilation=dilation, groups=d) if kind == 'dw' else
                     nn.Sequential(nn.Linear(t, time_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(time_hidden, t)))
        width = feedforward or 2*d
        self.channel = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.time(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel(self.norm2(x))


class Route1Model(nn.Module):
    def __init__(self, config, statistics):
        super().__init__()
        c = config['model']; d = c['d_model']; t = c['history_length']; h = c['horizon']
        self.settings, self.history = c, t
        self.reference_options = reference_options(config)
        self.spatial_encoding = c.get('spatial_encoding', 'hierarchical_ge')
        self.motion_input = c.get('motion_input', 'observed')
        self.fusion_kind = c.get('fusion', 'bidirectional')
        self.decoder_kind = c.get('decoder', 'integrated_basis')
        if self.spatial_encoding not in ('hierarchical_ge', 'fine_ge', 'continuous'):
            raise ValueError('Unknown spatial encoding')
        if self.motion_input not in ('observed', 'masked'): raise ValueError('Unknown motion input')
        if self.fusion_kind not in ('bidirectional', 'concat', 'space_queries_motion', 'motion_queries_space'):
            raise ValueError('Unknown fusion')
        if self.decoder_kind not in ('integrated_basis', 'direct'): raise ValueError('Unknown decoder')
        if self.decoder_kind == 'direct' and c['initial_velocity']:
            raise ValueError('Direct residual head does not use an initial-velocity head')
        self.levels = statistics['geo_bits']
        if len(self.levels) != 3 or any(len(x) != 3 for x in self.levels):
            raise ValueError('Three GE scales with three axes are required')
        if any(not (1 <= self.levels[0][i] < self.levels[1][i] < self.levels[2][i] <= 30) for i in range(3)):
            raise ValueError('GE prefixes must be strictly nested and at most 30 bits')
        for key in ('geo_lower', 'geo_upper', 'motion_mean', 'motion_scale'):
            self.register_buffer(key, torch.tensor(statistics[key], dtype=torch.float32))
        if (self.geo_upper <= self.geo_lower).any() or (self.motion_scale <= 0).any():
            raise ValueError('Invalid train-only statistics')
        geo_width = c.get('geo_level_dim', 16)
        if self.spatial_encoding == 'hierarchical_ge':
            self.geo_embeddings = nn.ModuleList([TemporalEmbedding(sum(bits), geo_width, c['embedding']) for bits in self.levels])
            self.geo_projection = nn.Linear(3*geo_width, d)
        elif self.spatial_encoding == 'fine_ge':
            # Keep total spatial embedding width D; do not conflate hierarchy with a 3x width reduction.
            self.geo_embeddings = nn.ModuleList([TemporalEmbedding(sum(self.levels[-1]), 3*geo_width, c['embedding'])])
            self.geo_projection = nn.Linear(3*geo_width, d)
        else:
            self.geo_embeddings = nn.ModuleList()
            self.geo_projection = None
            self.position_embedding = TemporalEmbedding(3, d, c['embedding'])
        self.motion_embedding = TemporalEmbedding(len(statistics['motion_mean']), d, c['embedding'])
        self.cross1 = nn.MultiheadAttention(d, c['heads'], c['dropout'], batch_first=True) if self.fusion_kind in ('bidirectional', 'space_queries_motion') else None
        self.cross2 = nn.MultiheadAttention(d, c['heads'], c['dropout'], batch_first=True) if self.fusion_kind in ('bidirectional', 'motion_queries_space') else None
        self.norm1 = nn.LayerNorm(d) if self.cross1 is not None else None
        self.norm2 = nn.LayerNorm(d) if self.cross2 is not None else None
        self.fusion_norm = nn.LayerNorm(d)
        self.fusion = nn.Linear(d*2, d)
        # A single shared time encoding; no second encoding in the backbone.
        pe = torch.zeros(t, d); steps = torch.arange(t)[:, None]
        frequencies = torch.exp(torch.arange(0, d, 2)*(-math.log(10000.)/d))
        pe[:, 0::2] = torch.sin(steps*frequencies)
        pe[:, 1::2] = torch.cos(steps*frequencies[:d//2])
        self.register_buffer('time_encoding', pe)
        kind = c['backbone']
        depth = c.get('backbone_layers') or {'dw': 4, 'mlp': 3, 'transformer': 2}.get(kind)
        feedforward = c.get('dim_feedforward', 2*d)
        if kind == 'transformer':
            self.backbone = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, c['heads'], feedforward,
                            c['dropout'], activation='gelu', batch_first=True, norm_first=True), depth,
                            enable_nested_tensor=False)
        elif kind in ('dw', 'mlp'):
            self.backbone = nn.Sequential(*[MixerBlock(d, t, kind, 2**i, c['dropout'], feedforward,
                            c.get('temporal_hidden_dim', 48)) for i in range(depth)])
        else:
            raise ValueError('Unknown backbone')
        pool_width = c.get('pool_hidden_dim', 0)
        self.pool = nn.Sequential(nn.Linear(2*d, pool_width), nn.GELU(), nn.Linear(pool_width, d)) if pool_width else nn.Linear(2*d, d)
        head_width = c.get('head_hidden_dim', 0)
        self.coefficient_hidden = nn.Sequential(nn.Linear(d, head_width), nn.GELU(), nn.Dropout(c['dropout'])) if head_width else nn.Identity()
        self.output_coefficients = h if self.decoder_kind == 'direct' else c['basis_k']
        self.head = nn.Linear(head_width or d, 3*self.output_coefficients)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.velocity_head = nn.Linear(d, 3) if c['initial_velocity'] else None
        if self.velocity_head is not None:
            nn.init.zeros_(self.velocity_head.weight); nn.init.zeros_(self.velocity_head.bias)
        dt = config['data']['raw_dt_seconds']*config['data']['period_raw_rows']
        self.kalman = KalmanBaseline(dt, h, **config['kalman'])
        self.decoder = (DirectResidualDecoder(h, dt, statistics['residual_scale']) if self.decoder_kind == 'direct' else
                        IntegratedBasisDecoder(h, c['basis_k'], dt, statistics['residual_scale'],
                                               c['integration_order'], c['initial_velocity']))

    def physical(self, positions):
        return reference_trajectory(positions, self.kalman, **self.reference_options)

    def geo_codes(self, positions):
        clipped = (positions < self.geo_lower) | (positions >= self.geo_upper)
        full_bits = torch.tensor(self.levels[-1], device=positions.device)
        sizes = 2**full_bits
        quantized = torch.floor((positions-self.geo_lower)/(self.geo_upper-self.geo_lower)*sizes).long()
        quantized = torch.minimum(quantized.clamp_min(0), sizes-1)
        outputs = []
        for level in self.levels:
            parts = []
            for axis, bits in enumerate(level):
                prefix = quantized[..., axis] >> (self.levels[-1][axis]-bits)
                shifts = torch.arange(bits-1, -1, -1, device=positions.device)
                parts.append(((prefix[..., None] >> shifts) & 1).float())
            outputs.append(torch.cat(parts, -1))
        return outputs, clipped

    def forward(self, past_positions_m, past_motion):
        if past_positions_m.shape[1:] != (self.history, 3) or past_motion.shape[:2] != past_positions_m.shape[:2]:
            raise ValueError('Historical input shape differs from model configuration')
        if not torch.isfinite(past_motion).all():
            raise ValueError('NASA cache requires finite motion features')
        physical = self.physical(past_positions_m)
        codes, clipped = self.geo_codes(past_positions_m)
        if self.spatial_encoding == 'continuous':
            normalized = 2*(past_positions_m-self.geo_lower)/(self.geo_upper-self.geo_lower)-1
            s = self.position_embedding(normalized)
        else:
            selected_codes = codes if self.spatial_encoding == 'hierarchical_ge' else codes[-1:]
            s = self.geo_projection(torch.cat([layer(code) for layer, code in zip(self.geo_embeddings, selected_codes)], -1))
        s = s + self.time_encoding
        motion = (past_motion-self.motion_mean)/self.motion_scale
        if self.motion_input == 'masked': motion = torch.zeros_like(motion)
        u = self.motion_embedding(motion) + self.time_encoding
        if self.cross1 is not None: s = self.norm1(s + self.cross1(s, u, u, need_weights=False)[0])
        if self.cross2 is not None: u = self.norm2(u + self.cross2(u, s, s, need_weights=False)[0])
        z = self.backbone(self.fusion_norm(self.fusion(torch.cat((s, u), -1))))
        pooled = self.pool(torch.cat((z[:, -1], z.mean(1)), -1))
        coefficients = self.head(self.coefficient_hidden(pooled)).reshape(-1, self.output_coefficients, 3)
        residual = self.decoder(coefficients, self.velocity_head(pooled) if self.velocity_head is not None else None)
        pred = physical['baseline_enu'] + residual @ physical['rotation'].transpose(-1, -2)
        return dict(physical, pred_enu=pred, residual_local=residual, coefficients=coefficients, geo_clipped=clipped)
