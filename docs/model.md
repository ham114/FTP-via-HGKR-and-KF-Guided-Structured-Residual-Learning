# Model and coordinates

The historical inputs are positions `[E,N,ALT]` in metres and 13 continuous motion channels. The latter are ordered as sin(pitch, roll, heading, track), cos(pitch, roll, heading, track), ground speed, altitude rate, longitudinal acceleration, vertical acceleration and lateral acceleration. Angles are converted from degrees before sin/cos expansion. Standardization uses training-only statistics.

Three strictly nested binary prefixes represent the same quantized position at coarse, middle and fine resolutions. Each level has a temporal embedding; their outputs are concatenated and projected to D=768. The continuous motion stream has a separate temporal embedding. A shared sinusoidal time encoding is added once.

Fusion is sequential: spatial tokens query the motion stream, then motion tokens query the **updated** spatial stream. Concatenation and a linear projection feed the temporal backbone. Available backbones are a depthwise temporal mixer, a temporal MLP and a Transformer encoder. Pooling concatenates the last historical token and temporal mean, followed by the coefficient head.

A fixed per-axis constant-velocity Kalman filter uses only observed positions, with continuous white-acceleration process noise and Joseph covariance updates in float64. By default the reference trajectory is re-anchored at the actual last observed position and extrapolated using the filtered velocity. Its horizontal direction defines a fixed motion-aligned coordinate frame for the forecast window; low-speed cases fall back to a valid historical displacement or identity direction.

The default head outputs K=6 coefficients per coordinate. A fixed DCT basis and second-order integration response map the coefficients into 36 local position residuals, scaled by training residual RMS. The output is the KF reference plus the residual rotated back into E/N/ALT coordinates. The final linear layer starts at zero, so the initial prediction equals the physical reference. Neither the neural network nor the KF receives future values at inference.

Training uses position SmoothL1 loss with fixed physical scales, optional velocity loss, AdamW, gradient clipping and validation-ADE early stopping. The decoder supports first-/second-order integration and controlled position-only/direct-head ablations.

ADE (also called MDE in the implementation) is mean three-dimensional Euclidean error over windows and forecast points. FDE is mean three-dimensional error at the final forecast point. Other recorded metrics include horizontal ADE, per-axis MAE/RMSE and per-horizon errors. Positions and these distance metrics are in metres. No phase labels are model inputs.
