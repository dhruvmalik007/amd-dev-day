## correctness to performance:

HF kernels on AMD instinct:

## Forward pass, three layers:

->  Model code: transformer modelling files, plain PyTorch
    : Higher level desciption: should be implemented based 

->  Provindg on the CI on instinct:
    : 0.03 % ( less than 0.05 %) AMD rate.

->  In decoding steps:
    -> RMSNorm takes across the 25% of time.

-> Flash attentin 

