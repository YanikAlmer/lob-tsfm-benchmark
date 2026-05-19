# Representation choice audit

Per-model: chosen signal vs the empirical best, computed from
`evaluation_master/repr/by_signal.csv` (mean over stocks × horizons
at ctx=512).

| Model | Chosen | Acc | bAcc | Best by Acc | Best Acc | Δacc | Best by bAcc | Best bAcc | ΔbAcc | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| chronos2 | mid_z | 0.3731 | 0.3711 | mid_z | 0.3731 | +0.0000 | mid_z | 0.3711 | +0.0000 | match |
| moirai2 | spread | 0.3556 | 0.3517 | spread | 0.3556 | +0.0000 | spread | 0.3517 | +0.0000 | match |
| toto | mid | 0.3736 | 0.3822 | mid | 0.3736 | +0.0000 | mid | 0.3822 | +0.0000 | match |
| timesfm | spread | 0.3833 | 0.3749 | mid | 0.3895 | +0.0062 | mid_z | 0.3752 | +0.0003 | within-noise tie at top (mid, mid_z, spread within 0.6pp); spread retained as the microstructure-stationary input |
| sundial | mid | 0.3587 | 0.3617 | ret | 0.3795 | +0.0208 | ret | 0.3666 | +0.0049 | deviation from empirical best (ret +2.1pp acc); mid retained to (i) enable the unit-consistent mid-domain bridge, (ii) avoid the input-output self-reference where ret is itself the predicted quantity |
