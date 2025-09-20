## Important Links
- **Project Proposal:** https://docs.google.com/document/d/1jGBTGhp9q1LW1UyG7WfaMTZnzMOXj7YVdGABN1Pm-FQ/edit?usp=sharing

## Background Information
- TODO: I will find some resources and paste them here soon

## Relevant Libraries

### Simulation
There are three noteworthy repositories:
1. [LibCacheSim](https://github.com/1a1a11a/libCacheSim)
    - is the main repository which will drive simulations
    - it is worth noting that this simulator **does** support simulating cache admission algorithms
    - you do not need to know this codebase and we will likely not work with it directly
2. [LibCacheSim-Python](https://github.com/cacheMon/libCacheSim-python)
    - is the official python binding which can be used to run simulations conveniently using Python, using LibCacheSim as a backend
    - it is worth looking at their examples in this codebase, as they are relatively simple and show you how to run basic simulations
    - although this is what we will use to interface with LibCacheSim, it does not have bindings for LibCacheSim's admission algorithms
3. [LibCacheSim-Python-Fork](https://github.com/AlexSutila/libCacheSim-python)
    - this is literally just a fork of LibCacheSim-Python, but implements bindings allowing us to run simulations with LibCacheSim's existing cache admission algorithms
    - it also includes support for creating custom admission policies, which is what we will need - a custom admission policy is where our inference with the binary classifier will be performed
    - we can use this directly for our project as it adheres to the requirements we need from a Python binding of LibCacheSim

The third repository is the repository which will hold the most significance for our use case

##### Dependencies
For linux:
1. cmake
2. python3
3. g++ is necessary for compiling the backend LibCacheSim repository
4. pybind11 (this is both a python package, and a seperate linux package)

### DataSets
1. [cache_dataset](https://github.com/cacheMon/cache_dataset)
    - A large list of already parsed traces, all in the same format supported by the python binding described up above
