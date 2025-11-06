## Trained Model Weights
All models were pushed using Git-LFS. You will notice two different naming schemes:
1. `{lstm,gru}_model_perliminary.pth` - Are our first initial round of models
2. `{lstm,gru}_model.pth` - Are our final trained models

### Perliminary Models
Just for proof of concept
- Only one layer, so they don't perform that well
- Missing `time_since_last_bucket_access` feature
- Doesn't take advantage of spatial locality

### Final Models
These models are to be used in the final pipeline
- Three layers, so they pick up on the patterns better
- Were trained on all five features, including `time_since_last_bucket_access`
- Takes advantage of both spatial and temporal locality
