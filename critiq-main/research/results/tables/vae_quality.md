# beta-VAE quality (targets: active units >= 16, aux R2 >= 0.5, silhouette >= 0.3)

| variant | active_units | aux_r2_test | silhouette | ood_rate_test | ood_rate_holdout | recon_thr | maha_thr | epochs |
|---|---|---|---|---|---|---|---|---|
| vae | 7 | 0.011 | 0.645 | 0.008 | 0.007 | 4.700 | 6.408 | 57 |
| vae_plain | 32 | — | 0.196 | 0.010 | 0.009 | 0.133 | 4.940 | 40 |
