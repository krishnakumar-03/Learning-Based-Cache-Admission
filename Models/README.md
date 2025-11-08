## Trained Model Weights
All models were pushed using Git-LFS.

### Perliminary Models
First round of models, ended up performing better
- Missing `time_since_last_bucket_access` feature
- Doesn't take advantage of spatial locality

### Archived Models
Models that did not end up performing as well
- Were trained on all five features, including `time_since_last_bucket_access`
- Takes advantage of both spatial and temporal locality
